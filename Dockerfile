FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /var/task

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==1.13.1 torchvision==0.14.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir awslambdaric

ENV TORCH_HOME=/var/task/.cache/torch
ENV PYTORCH_HOME=/var/task/.cache/torch
RUN mkdir -p /var/task/.cache/torch && python - <<'PY'
import os
os.environ["TORCH_HOME"] = "/var/task/.cache/torch"
os.environ["PYTORCH_HOME"] = "/var/task/.cache/torch"
import torch.hub as hub
hub.set_dir("/var/task/.cache/torch")
from facenet_pytorch import InceptionResnetV1
InceptionResnetV1(pretrained="vggface2").eval()
print("facenet_pytorch vggface2 weights cached in image.")
PY

RUN chmod -R a+r /var/task/.cache/torch

# COPY face-detection/fd_lambda.py ./fd_lambda.py
COPY face-recognition/fr_lambda.py ./fr_lambda.py
COPY resnetV1_video_weights_1.pt ./resnetV1_video_weights_1.pt

ENTRYPOINT ["/usr/local/bin/python", "-m", "awslambdaric"]
CMD ["fr_lambda.handler"]
