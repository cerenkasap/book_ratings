"""Fit the chosen model on all clean rows and save it for the API.

Run with: python -m book_ratings.train
"""

from pathlib import Path

import joblib

from .data import load_books
from .models import blend

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def main(path=MODEL_PATH):
    df = load_books()
    bundle = {
        "model": blend().fit(df, df["average_rating"]),
        "authors": set(df["first_author"]),
        "typical_rating": float(df["average_rating"].median()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    print(f"Trained on {len(df)} rows, saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
