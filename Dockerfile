FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_CONFIG=production \
    RATELIMIT_STORAGE_URI=memory:// \
    PORT=5000

WORKDIR /app

# System libraries required by OpenCV, Ultralytics, and psycopg2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-runtime.txt

COPY . .

# Reassemble models/best.pt from split chunks and ensure runtime directories exist
RUN cat models/parts/best.pt.part* > models/best.pt && \
    mkdir -p instance output/analyses output/pipeline webapp/uploads

EXPOSE 5000

# Single worker with 4 threads keeps YOLOv8s-seg memory footprint bounded (~1 copy in RAM)
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 180 wsgi:app"]
