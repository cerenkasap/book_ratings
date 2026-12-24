"""Demo page and JSON API: send what is printed on a book, get an estimated Goodreads rating.

Run with: flask --app book_ratings.app run
"""

import json
import os

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .data import add_features
from .paths import MODELS

PREDICTIONS = Counter("book_ratings_predictions", "Books rated", ["author"])
RATING = Histogram(
    "book_ratings_predicted_rating",
    "Predicted ratings, to spot a shift in live predictions",
    buckets=[3.0, 3.4, 3.6, 3.8, 3.9, 4.0, 4.1, 4.2, 4.4, 4.6, 5.0],
)
LATENCY = Histogram("book_ratings_predict_seconds", "Time to rate one book")
MAX_TEXT = 300

FIELDS = {
    "title": str,
    "authors": str,
    "publisher": str,
    "language_code": str,
    "num_pages": int,
    "publication_year": int,
}


def validate(body):
    if not isinstance(body, dict):
        return ["send a JSON object"]
    errors = []
    for name, kind in FIELDS.items():
        value = body.get(name)
        if name not in body:
            errors.append(f"{name} is missing")
        elif type(value) is not kind:
            errors.append(f"{name} must be {'text' if kind is str else 'a whole number'}")
        elif kind is str and not value.strip():
            errors.append(f"{name} must not be empty")
        elif kind is str and len(value) > MAX_TEXT:
            errors.append(f"{name} must be at most {MAX_TEXT} characters")
        elif name == "num_pages" and not 1 <= value <= 10_000:
            errors.append("num_pages must be between 1 and 10000")
        elif name == "publication_year" and not 1000 <= value <= 2100:
            errors.append("publication_year must be between 1000 and 2100")
    return errors


def create_app(model_dir=MODELS):
    bundle = joblib.load(model_dir / "model.joblib")  # once at start-up, not on every request
    demo = json.loads((model_dir / "demo.json").read_text())
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.after_request
    def security_headers(response):
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/demo.json")
    def demo_data():
        return jsonify(demo)

    @app.get("/health")
    def health():
        return jsonify(
            status="ok",
            version=os.environ.get("MODEL_VERSION", "local"),
            test_mae=demo["held_out"]["model"]["mae"],
        )

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), content_type=CONTENT_TYPE_LATEST)

    @app.post("/predict")
    @LATENCY.time()
    def predict():
        body = request.get_json(silent=True)
        errors = validate(body)
        if errors:
            return jsonify(errors=errors), 400
        row = add_features(pd.DataFrame([{name: body[name] for name in FIELDS}]))
        rating = min(max(float(bundle["model"].predict(row)[0]), 1.0), 5.0)
        known = row["first_author"].iloc[0] in bundle["authors"]
        PREDICTIONS.labels("known" if known else "new").inc()
        RATING.observe(rating)
        return jsonify(
            predicted_rating=round(rating, 2),
            typical_rating=bundle["typical_rating"],
            author_in_training_data=known,
            typical_error=bundle["typical_error"]["known_author" if known else "new_author"],
        )

    return app
