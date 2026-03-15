import sys
import os
import time
import json
import base64
import io
import threading
import traceback
import concurrent.futures
import numpy as np
from PIL import Image
import boto3

import awsiot.greengrasscoreipc
import awsiot.greengrasscoreipc.client as client
from awsiot.greengrasscoreipc.model import (
    SubscribeToTopicRequest,
    SubscriptionResponseMessage,
    UnauthorizedError
)

# student id stuff
my_id = "1233362873"
topic_name = "clients/" + my_id + "-IoTThing"
queue_name = my_id + "-req-queue"
region = "us-east-1"

print("Starting Face Detection Component for " + my_id)

# import the face detection library
try:
    from facenet_pytorch.models.mtcnn import MTCNN
except ImportError:
    # fix path for greengrass
    sys.path.insert(0, '/greengrass/v2/packages/artifacts/com.clientdevices.FaceDetection/1.0.0/facenet_pytorch')
    from models.mtcnn import MTCNN

print("Initializing MTCNN model...")
# setting up the detector
detector = MTCNN(
    image_size=160, 
    margin=20, 
    min_face_size=40, 
    keep_all=False, 
    select_largest=True, 
    post_process=False,
    device='cpu'
)
print("MTCNN initialized successfully")

# connect to sqs
try:
    sqs = boto3.client("sqs", region_name=region)
    q_url = sqs.get_queue_url(QueueName=queue_name)["QueueUrl"]
    print("SQS Queue URL: " + q_url)
except Exception as err:
    print("Error initializing SQS: " + str(err))
    q_url = None

# using thread pool for speed
pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

img_buffer = io.BytesIO()

# keeping track of what we did
done_requests = set()
lock = threading.Lock()

def get_image_from_text(txt):
    b = base64.b64decode(txt)
    return Image.open(io.BytesIO(b)).convert("RGB")

def find_face(img):
    try:
        # resizing if too big
        limit = 640
        w, h = img.size
        if max(w, h) > limit:
            ratio = limit / max(w, h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)
            img = img.resize((new_w, new_h), Image.BILINEAR)
        
        # run detection
        res, probs = detector.detect(img)

        box = res[0]
        
        # crop it
        x1 = int(box[0])
        y1 = int(box[1])
        x2 = int(box[2])
        y2 = int(box[3])
        
        face = img.crop((x1, y1, x2, y2))
        
        return face.resize((160, 160), Image.BILINEAR)

    except Exception as e:
        print("Detection error: " + str(e))
        traceback.print_exc()
        return None

def upload_to_cloud(face, req_id, fname):
    if not q_url:
        print("SQS URL not available.")
        return

    try:
        # clear buffer
        img_buffer.seek(0)
        img_buffer.truncate(0)
        
        # save as jpeg
        face.save(img_buffer, format="JPEG", quality=75, optimize=False)
        encoded = base64.b64encode(img_buffer.getvalue()).decode("utf-8")

        msg = {
            "request_id": req_id,
            "filename": fname,
            "face": encoded,
        }

        sqs.send_message(
            QueueUrl=q_url,
            MessageBody=json.dumps(msg)
        )
        print("Sent face for " + fname + " to SQS.")
        
    except Exception as e:
        print("SQS upload failed: " + str(e))

def handle_msg(payload):
    try:
        d = json.loads(payload)
        img_str = d.get("encoded")
        rid = d.get("request_id")
        fname = d.get("filename")

        # check duplicates
        with lock:
            if rid in done_requests:
                print("Skipping duplicate request: " + rid)
                return
            done_requests.add(rid)

        print("Processing " + rid + " for file " + fname)

        if not img_str:
            print("Missing image data")
            return

        t1 = time.time()
        
        pic = get_image_from_text(img_str)
        face_pic = find_face(pic)

        upload_to_cloud(face_pic, rid, fname)
        
        t2 = time.time()
        print("Detection latency: " + str(round(t2 - t1, 3)) + "s")
        
    except Exception as e:
        print("Processing error: " + str(e))
        traceback.print_exc()

class MyHandler(client.SubscribeToTopicStreamHandler):
    def __init__(self):
        super().__init__()

    def on_stream_event(self, event: SubscriptionResponseMessage) -> None:
        try:
            msg = None
            if event.binary_message is not None:
                msg = bytes(event.binary_message.message).decode("utf-8")
            elif event.json_message is not None:
                msg = json.dumps(event.json_message.message)
            else:
                print("Empty message received")
                return

            # process in background
            pool.submit(handle_msg, msg)

        except Exception as e:
            print("Handler exception: " + str(e))

    def on_stream_error(self, err: Exception) -> bool:
        print("Stream error: " + str(err))
        return True

    def on_stream_closed(self) -> None:
        print("Stream closed")

def start():
    print("Subscribing to topic: " + topic_name)

    try:
        ipc = awsiot.greengrasscoreipc.connect()
        
        req = SubscribeToTopicRequest()
        req.topic = topic_name
        
        stream_handler = MyHandler()
        
        op = ipc.new_subscribe_to_topic(stream_handler)
        op.activate(req)
        
        fut = op.get_response()
        fut.result(10)
        
        print("Subscription active. Waiting for messages...")
        
        while True:
            time.sleep(10)

    except UnauthorizedError:
        print("Unauthorized error.")
        traceback.print_exc()
    except Exception as e:
        print("Main loop error: " + str(e))
        traceback.print_exc()
    finally:
        pool.shutdown(wait=True)

if __name__ == "__main__":
    start()