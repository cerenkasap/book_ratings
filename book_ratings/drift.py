"""Compare books with the data a model was trained on, using the population stability index.

PSI measures how far a distribution moved. Common reading: below 0.1 is stable, 0.1 to 0.25 is
worth watching, above 0.25 is a significant shift.

Run with: python -m book_ratings.drift --data new_books.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .data import DATA_PATH, load_books
from .paths import MODELS

WATCH, ALERT = 0.1, 0.25
NUMERIC = ["num_pages", "publication_year", "n_contributors", "volume", "predicted_rating"]
CATEGORICAL = ["language"]


def _shares(values, edges=None):
    if edges is not None:
        values = np.searchsorted(edges, values.astype(float), side="right")
        values = np.char.mod("%d", values)
    names, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return {str(k): float(n / counts.sum()) for k, n in zip(names, counts, strict=True)}


def build_profile(books, predictions):
    """Summarise the training data, so a later check does not need the rows themselves."""
    frame = books.assign(predicted_rating=predictions)
    profile = {}
    for column in NUMERIC:
        edges = sorted({float(q) for q in frame[column].quantile(np.linspace(0.1, 0.9, 9))})
        profile[column] = {"edges": edges, "shares": _shares(frame[column], edges)}
    for column in CATEGORICAL:
        profile[column] = {"edges": None, "shares": _shares(frame[column])}
    return profile


def psi(expected, actual, floor=1e-4):
    total = 0.0
    for key in expected.keys() | actual.keys():
        e, a = max(expected.get(key, 0), floor), max(actual.get(key, 0), floor)
        total += (a - e) * np.log(a / e)
    return float(total)


def check(books, predictions, profile):
    frame = books.assign(predicted_rating=predictions)
    values = {
        column: round(psi(ref["shares"], _shares(frame[column], ref["edges"])), 4)
        for column, ref in profile.items()
    }
    worst = max(values.values())
    status = "alert" if worst > ALERT else "watch" if worst > WATCH else "stable"
    return {
        "rows": len(books),
        "status": status,
        "psi": dict(sorted(values.items(), key=lambda item: -item[1])),
    }


def expected_error(books, bundle):
    """Accuracy depends on whether the author is known, so a new mix of authors changes it."""
    known = float(books["first_author"].isin(bundle["authors"]).mean())
    errors = bundle["typical_error"]
    mae = known * errors["known_author"] + (1 - known) * errors["new_author"]
    return {"known_author_share": round(known, 4), "expected_mae": round(mae, 4)}


def main():
    parser = argparse.ArgumentParser(description="Check books for drift from the training data")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODELS / "model.joblib")
    parser.add_argument(
        "--profile", type=Path, help="compare with the profile.json of another release"
    )
    parser.add_argument("--report-only", action="store_true", help="exit normally on an alert")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    books = load_books(args.data)
    profile = json.loads(args.profile.read_text()) if args.profile else bundle["profile"]
    report = check(books, bundle["model"].predict(books), profile)
    if not args.profile:
        report |= expected_error(books, bundle)
    print(json.dumps(report, indent=2))
    if report["status"] == "alert" and not args.report_only:
        raise SystemExit("Significant drift: review the data before trusting new predictions.")


if __name__ == "__main__":
    main()
