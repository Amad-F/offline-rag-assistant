FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# CPU-only PyTorch keeps the image a few GB smaller than the default CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model at build time so the container works with no internet
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app
COPY sample_data ./sample_data
# The retrieval benchmark, so it can run inside the image with the baked-in embedding model
COPY eval ./eval

EXPOSE 8000
CMD ["sh", "-c", "python -m app.indexer && uvicorn app.server:app --host 0.0.0.0 --port 8000"]
