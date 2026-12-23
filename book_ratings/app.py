"""Small JSON API: send what is printed on a book, get an estimated Goodreads rating.

Run with: flask --app book_ratings.app run
"""

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from .data import add_features
from .train import MODEL_PATH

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
        elif name == "num_pages" and not 1 <= value <= 10_000:
            errors.append("num_pages must be between 1 and 10000")
        elif name == "publication_year" and not 1000 <= value <= 2100:
            errors.append("publication_year must be between 1000 and 2100")
    return errors


def create_app(model_path=MODEL_PATH):
    bundle = joblib.load(model_path)  # once at start-up, not on every request
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        errors = validate(body)
        if errors:
            return jsonify(errors=errors), 400
        row = add_features(pd.DataFrame([{name: body[name] for name in FIELDS}]))
        rating = float(bundle["model"].predict(row)[0])
        return jsonify(
            predicted_rating=round(min(max(rating, 1.0), 5.0), 2),
            typical_rating=bundle["typical_rating"],
            author_in_training_data=row["first_author"].iloc[0] in bundle["authors"],
        )

    return app
