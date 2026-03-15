import os
import json
import base64
import io
import boto3
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import InceptionResnetV1, fixed_image_standardization

# env vars setup
os.environ.setdefault("TORCH_HOME", "/var/task/.cache/torch")
os.environ.setdefault("PYTORCH_HOME", "/var/task/.cache/torch")

sqs = boto3.client("sqs", region_name=os.getenv("AWS_REGION", "us-east-1"))
resp_q = os.environ["RESP_Q_URL"]

# threads config
torch.set_num_threads(2)

# load the model
model = InceptionResnetV1(pretrained="vggface2").eval().to("cpu")

weights_path = "/var/task/resnetV1_video_weights_1.pt"

try:
    saved_data = torch.load(weights_path, map_location="cpu")
    
    if isinstance(saved_data, list) and len(saved_data) == 2:
        emb_list = saved_data[0]
        name_list = saved_data[1]
    else:
        emb_list = saved_data["embeddings"]
        name_list = saved_data["names"]

    # making tensor
    known_embs = torch.stack(emb_list).detach().cpu()
    
    if known_embs.dim() == 3:
        known_embs = known_embs.squeeze(1)

    # normalize at start
    known_embs = torch.nn.functional.normalize(known_embs, p=2, dim=1)

    known_names = name_list

except Exception as err:
    print("Error loading weights: " + str(err))
    known_embs = None
    known_names = []

# temp buffer
tmp_arr = np.zeros((160, 160, 3), dtype=np.float32)

def decode_img(b64str):
    data = base64.b64decode(b64str)
    f = io.BytesIO(data)
    return Image.open(f).convert("RGB")

def prep_img(img):
    # converting to numpy
    arr = np.array(img, dtype=np.float32)
    
    # make tensor
    t = torch.from_numpy(arr).permute(2, 0, 1)
    std_t = fixed_image_standardization(t)
    return std_t.unsqueeze(0)

THRESHOLD = 1.0

def recognize(face):
    if known_embs is None:
        return "Unknown"

    processed = prep_img(face)

    with torch.no_grad():
        q_emb = model(processed)
        q_norm = torch.nn.functional.normalize(q_emb, p=2, dim=1)
    
    # math stuff for distance
    # calculating cosine similarity
    sim = torch.mm(q_norm, known_embs.t())
    dists = torch.sqrt(2 - 2 * sim).squeeze()
    
    min_val, min_idx = torch.min(dists, dim=0)
    final_dist = min_val.item()
    
    print("Nearest Match: " + known_names[min_idx.item()] + " (" + str(round(final_dist, 4)) + ")")

    if final_dist > THRESHOLD:
        return "Unidentified"

    return known_names[min_idx.item()]

def handler(event, context):
    import time
    start = time.time()
    
    try:
        recs = event.get("Records", [])

        if not recs:
            return {"statusCode": 400, "body": json.dumps({"status": "error", "message": "No SQS records received"})}

        # loop through records
        for r in recs:
            t1 = time.time()
            
            body = json.loads(r["body"])
            face_str = body.get("face")
            req_id = body.get("request_id")

            if not face_str:
                continue

            pic = decode_img(face_str)
            res_name = recognize(pic)

            out = {
                "request_id": req_id, 
                "result": res_name
            }
            
            sqs.send_message(
                QueueUrl=resp_q, 
                MessageBody=json.dumps(out)
            )
            
            t2 = time.time()
            print("Recognition latency: " + str(round(t2 - t1, 3)) + "s | Result: " + str(out))

        total = time.time() - start
        print("Total handler time: " + str(round(total, 3)) + "s")
        
        return {"statusCode": 200, "body": json.dumps({"status": "ok"})}

    except Exception as e:
        print("Handler failed: " + str(e))
        return {"statusCode": 500, "body": json.dumps({"status": "error", "message": str(e)})}