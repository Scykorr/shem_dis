FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MAHD_HOST=0.0.0.0
ENV MAHD_PORT=8000
ENV MAHD_DATA_DIR=/data

COPY requirements.lock pyproject.toml README.md ./
COPY app ./app
COPY contracts ./contracts
COPY prompts ./prompts
COPY schemas ./schemas
COPY migrations ./migrations
COPY demo ./demo
COPY config.example.yaml ./

RUN pip install --no-cache-dir -r requirements.lock

EXPOSE 8000
VOLUME ["/data"]
CMD ["python", "-m", "app.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
