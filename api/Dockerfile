# SkyWarden API — slim, CPU-only inference image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /srv

COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Application code, model artifact, and knowledge base.
COPY api/app ./app
COPY models/skywarden.onnx ./models/skywarden.onnx
COPY knowledge ./knowledge

ENV MODEL_PATH=/srv/models/skywarden.onnx \
    KNOWLEDGE_DIR=/srv/knowledge

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
