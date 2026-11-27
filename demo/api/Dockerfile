FROM python:3.11-slim
WORKDIR /app
COPY demo/api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt
COPY router_app/classifier.py router_app/classifier.py
COPY router_app/artifacts/router.joblib router_app/artifacts/router.joblib
COPY bench/cost.py bench/cost.py
COPY bench/prices.yaml bench/prices.yaml
COPY demo/api demo/api
# HF Spaces run as uid 1000: keep the model cache inside /app and make it world readable
ENV HF_HOME=/app/.cache
# bake the embedding model into the image so cold starts do not download it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')" \
    && chmod -R a+rwX /app
EXPOSE 7860
CMD ["uvicorn", "demo.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
