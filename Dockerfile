# One stage, DB pre-seeded. Works on Hugging Face Spaces (Docker), Render, Railway, Fly.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user backend backend
COPY --chown=user frontend frontend
USER user
WORKDIR /app/backend
# The repo ships a seeded data/precomputed.db (with any OpenAI results you precomputed).
# Only rebuild it if it is missing.
RUN test -f data/precomputed.db || python -m app.seed
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
