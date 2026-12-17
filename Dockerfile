FROM python:3.10-slim

# Install dependency sistem untuk OpenCV & PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy & install dependencies dulu agar caching Docker optimal
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-api.txt

# Copy seluruh source code backend (api.py, best.pt, ood_thresh.txt, dll.)
COPY . .

# Buat folder cache Ultralytics & Matplotlib agar tidak error permission di Hugging Face
RUN mkdir -p /tmp/ultralytics /tmp/matplotlib && chmod -R 777 /tmp/ultralytics /tmp/matplotlib
ENV YOLO_CONFIG_DIR=/tmp/ultralytics
ENV MPLCONFIGDIR=/tmp/matplotlib

# Hugging Face Spaces mewajibkan port 7860
EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]