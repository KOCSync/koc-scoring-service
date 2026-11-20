FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    HF_HUB_DISABLE_TELEMETRY=1

# ffmpeg / ffprobe cho koc-content-worker (tách audio, đo độ dài video)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app app
COPY engine engine
COPY worker worker
COPY scripts scripts

# /models: named volume chứa model tải lần đầu (Docker chép quyền thư mục này sang volume mới)
RUN useradd --system --uid 1001 app && mkdir -p /models/hf && chown -R app /models
USER app

EXPOSE 8000
# koc-api: 1 worker uvicorn (cache bảng KOC + Isolation Forest trong bộ nhớ tiến trình)
# koc-content-worker: cùng image, command "python -m worker.content" (khai ở docker-compose.yml)
CMD ["uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--no-server-header", "--no-access-log"]
