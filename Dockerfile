# Train in the first stage, so the image always holds a model built from the code beside it.
# It runs on the build machine; only the small API stage is built for each platform.
FROM --platform=$BUILDPLATFORM python:3.13-slim AS train
WORKDIR /app
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY data data
COPY book_ratings book_ratings
RUN python -m book_ratings.train

FROM python:3.13-slim
WORKDIR /app
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY book_ratings book_ratings
COPY --from=train /app/models models
RUN useradd --create-home app
USER app
ARG MODEL_VERSION=local
ENV MODEL_VERSION=$MODEL_VERSION PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
# One process keeps memory low and the metrics in one place.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--worker-tmp-dir", "/dev/shm", "book_ratings.app:create_app()"]
