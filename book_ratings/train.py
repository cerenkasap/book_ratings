"""Test the chosen model on held-out books, then fit it on all clean rows for the API.

Run with: python -m book_ratings.train
Writes the model, its metrics, a drift profile and the demo's books to models/.
"""

import hashlib
import json

import joblib

from .data import DATA_PATH, load_books
from .drift import build_profile
from .models import baseline, blend
from .paths import MODELS
from .splits import SEED, scores, split

DEMO_BOOKS = 48
DEMO_MIN_RATINGS = 2000  # books that visitors have a chance of knowing


def demo_books(test, predictions, known):
    """A random sample of popular held-out books, with the held-out mix of known and new authors."""
    rows = test.assign(predicted=predictions, known_author=known)
    rows = rows[(rows["language"] == "eng") & (rows["ratings_count"] >= DEMO_MIN_RATINGS)]
    rows = rows.drop_duplicates("work_id")
    n_known = round(DEMO_BOOKS * known.mean())
    sample = [
        rows[rows["known_author"]].sample(n_known, random_state=SEED),
        rows[~rows["known_author"]].sample(DEMO_BOOKS - n_known, random_state=SEED),
    ]
    books = [
        {
            "title": " ".join(row.title.split()),
            "authors": ", ".join(row.authors.split("/")[:3]),
            "publisher": row.publisher,
            "num_pages": int(row.num_pages),
            "publication_year": int(row.publication_year),
            "ratings_count": int(row.ratings_count),
            "actual": float(row.average_rating),
            "predicted": round(float(row.predicted), 2),
            "known_author": bool(row.known_author),
        }
        for part in sample
        for row in part.itertuples()
    ]
    # Mix known and new authors on the shelf, in an order that never changes between builds.
    return sorted(books, key=lambda b: hashlib.sha256(b["title"].encode()).hexdigest())


def main(folder=MODELS):
    df = load_books()
    train, test = split(df)
    y_train, y_test = train["average_rating"], test["average_rating"]

    predictions = blend().fit(train, y_train).predict(test)
    median = baseline().fit(train, y_train).predict(test)
    known = test["first_author"].isin(train["first_author"]).to_numpy()

    def compare(rows):
        return {
            "rows": int(rows.sum()),
            "model": scores(y_test[rows], predictions[rows]),
            "median": scores(y_test[rows], median[rows]),
        }

    metrics = {
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "rows": {"train": len(train), "test": len(test), "final_fit": len(df)},
        "held_out": compare(known | ~known),
        "held_out_by_author": {"known_author": compare(known), "new_author": compare(~known)},
    }
    by_author = metrics["held_out_by_author"]

    model = blend().fit(df, df["average_rating"])
    profile = build_profile(df, model.predict(df))
    bundle = {
        "model": model,
        "authors": set(df["first_author"]),
        "typical_rating": float(df["average_rating"].median()),
        "typical_error": {name: part["model"]["mae"] for name, part in by_author.items()},
        "profile": profile,
    }
    demo = {
        "books": demo_books(test, predictions, known),
        "typical_rating": bundle["typical_rating"],
        "held_out": metrics["held_out"],
        "held_out_by_author": by_author,
        "authors": sorted(df["first_author"].value_counts().head(400).index),
    }

    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder / "model.joblib", compress=3)
    for name, content in {"metrics": metrics, "profile": profile, "demo": demo}.items():
        (folder / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n")
    print(f"Fitted on {len(df)} rows, saved to {folder}")
    print(json.dumps(metrics["held_out"]))


if __name__ == "__main__":
    main()
