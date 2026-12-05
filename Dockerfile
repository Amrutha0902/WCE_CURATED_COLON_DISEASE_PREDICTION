FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KERAS_BACKEND=tensorflow
ENV WCE_PRODUCTION=true
WORKDIR /app
COPY requirements-linux-py311-production.lock ./
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-linux-py311-production.lock
COPY . .
RUN useradd --system --create-home wce && mkdir -p /app/uploads && chown -R wce:wce /app/uploads
USER wce
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "2", "--timeout", "120", "app:app"]
