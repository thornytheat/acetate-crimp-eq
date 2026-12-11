FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config /app/config
COPY src /app/src
COPY tests ./tests
COPY pyproject.toml /app/pyproject.toml

RUN mkdir -p /data

EXPOSE 8080

CMD ["python3", "-m", "acetate_crimp_eq", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/data/tow_registry.sqlite"]
