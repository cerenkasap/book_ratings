"""Decide whether a newly trained model may be released.

Compares its held-out error with fixed limits and with the released model.

Run with: python -m book_ratings.gate --released released/metrics.json
"""

import argparse
import json
from pathlib import Path

from .paths import MODELS

MIN_IMPROVEMENT = 0.15  # how much lower the error must be than always guessing the median
MAE_TOLERANCE = 0.006  # about two standard errors on 2,096 held-out editions


def failures(candidate, released=None):
    model, median = candidate["held_out"]["model"]["mae"], candidate["held_out"]["median"]["mae"]
    new = candidate["held_out_by_author"]["new_author"]
    problems = []
    if model > median * (1 - MIN_IMPROVEMENT):
        problems.append(
            f"MAE {model:.3f} is not {MIN_IMPROVEMENT:.0%} below the median guess ({median:.3f})"
        )
    if new["model"]["mae"] > new["median"]["mae"]:
        problems.append("for new authors, the model is worse than guessing the median")
    if released:
        old = released["held_out"]["model"]["mae"]
        if model > old + MAE_TOLERANCE:
            problems.append(f"MAE rose from {old:.3f} in the released model to {model:.3f}")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Check a model against the release limits")
    parser.add_argument("--candidate", type=Path, default=MODELS / "metrics.json")
    parser.add_argument("--released", type=Path, help="metrics.json of the released model")
    args = parser.parse_args()

    candidate = json.loads(args.candidate.read_text())
    released = json.loads(args.released.read_text()) if args.released else None
    print("Compared with:", "the released model" if released else "fixed limits only")
    print(json.dumps(candidate["held_out"]))
    if problems := failures(candidate, released):
        raise SystemExit("Not released: " + "; ".join(problems))
    print("Passed")


if __name__ == "__main__":
    main()
