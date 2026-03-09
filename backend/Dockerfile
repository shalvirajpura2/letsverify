FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces uses port 7860
ENV PORT=7860
ENV HOST=0.0.0.0
ENV MAX_FILE_SIZE=10485760
ENV RATE_LIMIT_REQUESTS=30
ENV RATE_LIMIT_WINDOW=60

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
