import sys
import os
import csv
import torch
import warnings
from unittest.mock import MagicMock, patch
from PIL import Image

# --- CONFIGURATION ---
IMAGES_DIR = "/Users/pshar169/Documents/Project2-Part2/video_frames_100"
CSV_PATH = "/Users/pshar169/Documents/Project2-Part2/Results_video_frames_100.csv"
LOCAL_WEIGHTS_PATH = "./resnetV1_video_weights_1.pt"

# ==========================================
# 1. COMPREHENSIVE MOCKING BEFORE IMPORTS
# ==========================================
print("[Setup] Setting up comprehensive AWS mocking...")

# Set required Environment Variables
os.environ["RESP_Q_URL"] = "mock_queue_url"
os.environ["AWS_REGION"] = "us-east-1"

# Create a comprehensive mock structure for awsiot
awsiot_mock = MagicMock()
greengrasscoreipc_mock = MagicMock()
client_mock = MagicMock()
model_mock = MagicMock()

# Mock all the submodules and classes
sys.modules["awsiot"] = awsiot_mock
sys.modules["awsiot.greengrasscoreipc"] = greengrasscoreipc_mock
sys.modules["awsiot.greengrasscoreipc.client"] = client_mock
sys.modules["awsiot.greengrasscoreipc.model"] = model_mock
sys.modules["awsiot.greengrasscoreipc.clientv2"] = MagicMock()

# Mock the specific classes that fd_component imports
model_mock.SubscribeToTopicRequest = MagicMock
model_mock.SubscriptionResponseMessage = MagicMock
model_mock.UnauthorizedError = Exception

# Mock the client class
client_mock.SubscribeToTopicStreamHandler = MagicMock

# Mock Boto3
boto3_mock = MagicMock()
sys.modules["boto3"] = boto3_mock

print("[Setup] AWS mocking complete.")

# --- Redirect torch.load to local file ---
original_load = torch.load

def side_effect_torch_load(*args, **kwargs):
    path = args[0]
    if "/var/task/" in str(path) and "resnetV1_video_weights_1.pt" in str(path):
        print(f"[System] Redirecting load request from {path} -> {LOCAL_WEIGHTS_PATH}")
        return original_load(LOCAL_WEIGHTS_PATH, map_location="cpu")
    return original_load(*args, **kwargs)

# ==========================================
# 2. IMPORTING YOUR FILES
# ==========================================
print("[Setup] Importing your modules...")

# Patch torch.load during import
with patch('torch.load', side_effect=side_effect_torch_load):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import fr_lambda
        import fd_component

print("[Setup] Import successful. Modules are ready.")

# ==========================================
# 3. EXTRACT JUST THE DETECTION LOGIC
# ==========================================
# Since fd_component is full of AWS stuff, we'll extract just the detection function

def detect_face_local(input_image):
    """
    Extracted face detection logic without AWS dependencies
    """
    try:
        boxes, probabilities = fd_component.mtcnn_detector.detect(input_image)

        if boxes is None or len(boxes) == 0:
            return None
        
        # Get the face with highest confidence
        best_index = int(probabilities.argmax())
        confidence = probabilities[best_index]

        if confidence < 0.98:
            return None

        selected_box = boxes[best_index]
        
        cropped_face = input_image.crop((
            int(selected_box[0]), 
            int(selected_box[1]), 
            int(selected_box[2]), 
            int(selected_box[3])
        ))
        
        return cropped_face.resize((160, 160), Image.BILINEAR)

    except Exception as e:
        print(f"Detection error: {e}")
        return None

def recognize_face_local(face_image):
    """
    Extracted face recognition logic
    """
    return fr_lambda.identify_person_in_image(face_image)

# ==========================================
# 4. TEST LOOP
# ==========================================
def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: CSV file not found at {CSV_PATH}")
        return

    if not os.path.exists(IMAGES_DIR):
        print(f"Error: Images directory not found at {IMAGES_DIR}")
        return

    print("\n" + "="*80)
    print(f"{'FILENAME':<30} | {'EXPECTED':<15} | {'PREDICTED':<15} | {'STATUS'}")
    print("="*80)

    correct = 0
    total = 0

    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        header = next(reader, None)  # Skip header

        for row in reader:
            if not row or len(row) < 2:
                continue
            
            filename = row[0].strip()
            expected = row[1].strip()
            img_path = os.path.join(IMAGES_DIR, filename)

            if not os.path.exists(img_path):
                print(f"{filename:<30} | {expected:<15} | {'FILE NOT FOUND':<15} | SKIP")
                continue

            total += 1

            try:
                # 1. Load Image
                original_img = Image.open(img_path).convert("RGB")

                # 2. Detect Face
                face_crop = detect_face_local(original_img)

                if face_crop is None:
                    predicted = "No Face"
                else:
                    # 3. Recognize Face
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        predicted = recognize_face_local(face_crop)

                # 4. Compare
                is_correct = (predicted.lower() == expected.lower())
                status = "✓ PASS" if is_correct else "✗ FAIL"
                if is_correct:
                    correct += 1

                print(f"{filename:<30} | {expected:<15} | {predicted:<15} | {status}")

            except Exception as e:
                print(f"{filename:<30} | {expected:<15} | {'ERROR':<15} | {str(e)[:20]}")

    # Summary
    print("="*80)
    if total > 0:
        accuracy = (correct / total) * 100
        print(f"Total: {total} | Correct: {correct} | Accuracy: {accuracy:.2f}%")
    else:
        print("No images were processed.")
    print("="*80)

if __name__ == "__main__":
    main()