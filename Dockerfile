FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.cache/huggingface
WORKDIR /app

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding and reranking models into the image so containers don't download them
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY ragbot ./ragbot
COPY server ./server
COPY web ./web
COPY app.py api.py cli.py ./

# Run as a normal user. It may write only to the data folder and the model cache.
RUN useradd --create-home app && mkdir -p chroma_db && chown -R app chroma_db .cache
USER app

VOLUME /app/chroma_db
EXPOSE 8000
HEALTHCHECK --start-period=60s --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"

# Keep one worker: rate limits and the upload queue live in this process.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
