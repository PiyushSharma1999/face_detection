import os
import sys
import json
import base64
import io
import threading
import time
import traceback
import boto3
import numpy as np
from PIL import Image

import awsiot.greengrasscoreipc
import awsiot.greengrasscoreipc.client as client
from awsiot.greengrasscoreipc.model import (
    SubscribeToTopicRequest,
    SubscriptionResponseMessage,
    UnauthorizedError
)

ASU_ID = "1233362873"
MQTT_TOPIC_NAME = f"clients/{ASU_ID}-IoTThing"
SQS_REQUEST_QUEUE_NAME = f"{ASU_ID}-req-queue"
AWS_REGION = "us-east-1"

print(f"Starting Face Detection Component for {ASU_ID}")

try:
    from facenet_pytorch.models.mtcnn import MTCNN
except ImportError:
    sys.path.insert(0, '/greengrass/v2/packages/artifacts/com.clientdevices.FaceDetection/1.0.0/facenet_pytorch')
    from models.mtcnn import MTCNN

print("Initializing MTCNN model...")
mtcnn_detector = MTCNN(
    image_size=160, 
    margin=20, 
    min_face_size=40, 
    keep_all=False, 
    select_largest=False, 
    post_process=False,
    device='cpu'
)
print("MTCNN initialized successfully")

try:
    sqs_client = boto3.client("sqs", region_name=AWS_REGION)
    request_queue_url = sqs_client.get_queue_url(QueueName=SQS_REQUEST_QUEUE_NAME)["QueueUrl"]
    print(f"SQS Queue URL: {request_queue_url}")
except Exception as e:
    print(f"Error initializing SQS: {e}")
    request_queue_url = None

def decode_base64_image(base64_string):
    binary_data = base64.b64decode(base64_string)
    return Image.open(io.BytesIO(binary_data)).convert("RGB")

def detect_best_face(input_image):
    try:
        boxes, probabilities = mtcnn_detector.detect(input_image)

        if boxes is None or probabilities[0] is None:
            print("No face detected.")
            return None
        
        best_index = int(np.argmax(probabilities))
        confidence = probabilities[best_index]

        if confidence < 0.98:
            print(f"Low confidence ({confidence:.4f}), skipping.")
            return None

        selected_box = boxes[best_index]
        
        cropped_face = input_image.crop((
            selected_box[0], 
            selected_box[1], 
            selected_box[2], 
            selected_box[3]
        ))
        
        return cropped_face.resize((160, 160), Image.BILINEAR)

    except Exception as e:
        print(f"Detection error: {e}")
        traceback.print_exc()
        return None

def send_face_to_sqs(face_image, request_id, filename):
    if not request_queue_url:
        print("SQS URL not available.")
        return

    try:
        image_buffer = io.BytesIO()
        face_image.save(image_buffer, format="JPEG")
        encoded_face = base64.b64encode(image_buffer.getvalue()).decode("utf-8")

        message_body = {
            "request_id": request_id,
            "filename": filename,
            "face": encoded_face,
        }

        sqs_client.send_message(
            QueueUrl=request_queue_url,
            MessageBody=json.dumps(message_body)
        )
        print(f"Sent face for {filename} to SQS.")
        
    except Exception as e:
        print(f"SQS upload failed: {e}")

def process_message(payload_string):
    try:
        data = json.loads(payload_string)
        encoded_image = data.get("encoded")
        request_id = data.get("request_id")
        filename = data.get("filename")

        print(f"Processing {request_id} for file {filename}")

        if not encoded_image:
            print("Missing image data")
            return

        decoded_image = decode_base64_image(encoded_image)
        detected_face = detect_best_face(decoded_image)

        if detected_face is None:
            print(f"No valid face found in {filename}")
            return

        send_face_to_sqs(detected_face, request_id, filename)
        
    except Exception as e:
        print(f"Processing error: {e}")
        traceback.print_exc()

class StreamHandler(client.SubscribeToTopicStreamHandler):
    def __init__(self):
        super().__init__()

    def on_stream_event(self, event: SubscriptionResponseMessage) -> None:
        try:
            message_payload = None
            if event.binary_message is not None:
                message_payload = bytes(event.binary_message.message).decode("utf-8")
            elif event.json_message is not None:
                message_payload = json.dumps(event.json_message.message)
            else:
                print("Empty message received")
                return

            processing_thread = threading.Thread(target=process_message, args=(message_payload,))
            processing_thread.start()

        except Exception as e:
            print(f"Handler exception: {e}")

    def on_stream_error(self, error: Exception) -> bool:
        print(f"Stream error: {error}")
        return True

    def on_stream_closed(self) -> None:
        print("Stream closed")

def main():
    print(f"Subscribing to topic: {MQTT_TOPIC_NAME}")

    try:
        ipc_client = awsiot.greengrasscoreipc.connect()
        
        request = SubscribeToTopicRequest()
        request.topic = MQTT_TOPIC_NAME
        
        handler = StreamHandler()
        
        operation = ipc_client.new_subscribe_to_topic(handler)
        operation.activate(request)
        
        future = operation.get_response()
        future.result(10)
        
        print("Subscription active. Waiting for messages...")
        
        while True:
            time.sleep(10)

    except UnauthorizedError:
        print("Unauthorized error.")
        traceback.print_exc()
    except Exception as e:
        print(f"Main loop error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()