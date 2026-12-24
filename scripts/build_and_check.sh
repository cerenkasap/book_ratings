#!/usr/bin/env bash
# Build the image (which trains the model), then test the API, the quality gate and data drift.
# Usage: scripts/build_and_check.sh IMAGE VERSION
# Leaves the model files in ./image-models, so a release ships exactly what was checked.
set -euo pipefail

image=$1
version=$2
container=book-ratings-check

docker buildx build --load --build-arg MODEL_VERSION="$version" -t "$image" .

# The newest release holds the error to beat. Before the first release there is none.
released=$(mktemp -d)
chmod 755 "$released"
latest=$(gh release list --limit 1 --json tagName --jq '.[0].tagName // ""')
if [ -n "$latest" ]; then
  gh release download "$latest" --pattern metrics.json --pattern profile.json --dir "$released"
fi

docker rm -f "$container" >/dev/null 2>&1 || true
docker run -d --name "$container" -p 8000:8000 \
  -v "$PWD/data:/app/data:ro" -v "$released:/released:ro" "$image"
trap 'docker logs "$container" | tail -40; docker rm -f "$container" >/dev/null' EXIT

curl --retry 15 --retry-delay 2 --retry-all-errors -fsS localhost:8000/health
curl -fsS localhost:8000/ | grep -q "Can you beat the model?"
curl -fsS localhost:8000/predict -H 'Content-Type: application/json' -d @tests/example_request.json
curl -fsS localhost:8000/metrics | grep '^book_ratings_predictions_total{author="known"} 1.0'

rm -rf image-models
docker cp "$container:/app/models" image-models
if [ -n "$latest" ]; then
  docker exec "$container" python -m book_ratings.gate --released /released/metrics.json
  echo "Data compared with $latest:"
  docker exec "$container" python -m book_ratings.drift --report-only \
    --profile /released/profile.json | tee image-models/drift.json
else
  docker exec "$container" python -m book_ratings.gate
fi

# The same model also has to load on ARM servers. Training is cached, so only the API is rebuilt.
docker run --rm --privileged tonistiigi/binfmt --install arm64 >/dev/null
docker buildx build --load --platform linux/arm64 --build-arg MODEL_VERSION="$version" \
  -t book-ratings-arm64 .
docker run --rm --platform linux/arm64 book-ratings-arm64 python -c "
from book_ratings.app import create_app
print('ARM image answers', create_app().test_client().get('/health').json)"
