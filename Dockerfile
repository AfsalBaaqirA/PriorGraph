# syntax=docker/dockerfile:1

# ---- Frontend build ---------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Backend (+ served frontend) -------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only torch first (small image, no CUDA), then the rest.
COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# HF Spaces containers run as UID 1000.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user src ./src
COPY --from=web --chown=user /web/dist ./frontend/dist

USER user

# Pre-cache the embedding + reranker models so restarts never re-download them.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
 SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu'); \
 CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')" \
 && mkdir -p data/slices data/processed data/index data/raw/hf

EXPOSE 7860
# Honour $PORT (Vercel Container runtime / most PaaS); HF Spaces uses 7860.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
