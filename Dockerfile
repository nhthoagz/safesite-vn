# CPU inference image for the SafeSite-VN Gradio app.
# NOTE: built/tested is pending (Docker Engine is not available in this WSL env).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) CPU torch first (pytorch CPU wheelhouse), then the rest from PyPI.
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu

COPY . .

RUN pip install --no-cache-dir \
        "ultralytics>=8.3.0,<8.4.0" \
        "onnxruntime>=1.17" \
        "opencv-python-headless>=4.9" \
        "gradio>=4.44" \
        "numpy>=1.26" "pyyaml>=6.0" "python-dotenv>=1.0" "pydantic>=2.7"

ENV PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "app.py"]
