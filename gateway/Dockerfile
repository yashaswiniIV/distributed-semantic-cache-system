FROM python:3.11-slim

WORKDIR /app

# Install dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy gateway application code
COPY __init__.py main.py consistent_hash.py semantic_cache.py ./

# Pre-download the sentence-transformers model (384-dim embeddings)
# so the first request incurs no cold-start download latency
RUN python -c "from redisvl.utils.vectorize import HFTextVectorizer; HFTextVectorizer('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
