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
COPY app.py api.py cli.py ./

VOLUME /app/chroma_db
EXPOSE 8501 8000

# Default: Streamlit UI. For the API:  docker run ... ragbot uvicorn api:app --host 0.0.0.0
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
