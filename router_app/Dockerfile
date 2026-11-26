FROM python:3.11-slim
WORKDIR /app
COPY router_app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
COPY router_app/ .
COPY semantic_cache/keys.py .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
