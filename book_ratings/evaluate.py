"""Choose a model by cross-validation, score it once on held-out books, write the report.

Run with: python -m book_ratings.evaluate
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

from .data import load_books
from .models import ACTIVITY, CANDIDATES, baseline, blend

REPORTS = Path(__file__).resolve().parent.parent / "reports"
SEED = 0


def scores(y, pred):
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 4),
        "rmse": round(float(root_mean_squared_error(y, pred)), 4),
        "r2": round(float(r2_score(y, pred)), 4),
    }


def split(df):
    """80/20 split that keeps all editions of a book on the same side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(df, groups=df["work_id"]))
    return df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True)


def cv_scores(model, df, cv, groups=None):
    y = df["average_rating"].to_numpy()
    return scores(y, cross_val_predict(model, df, y, cv=cv, groups=groups, n_jobs=-1))


def recipe_2022(train, test):
    """The 2022 features and model: label-encoded text columns, IDs, counts, random forest."""
    cols = ["title", "authors", "publisher", "language"]
    nums = ["bookID", "num_pages", "ratings_count", "text_reviews_count", "publication_year"]
    x_train, x_test = train[nums].copy(), test[nums].copy()
    for col in cols:
        codes = LabelEncoder().fit(list(train[col]) + list(test[col]))
        x_train[col], x_test[col] = codes.transform(train[col]), codes.transform(test[col])
    forest = RandomForestRegressor(n_estimators=220, random_state=1, n_jobs=-1)
    return forest.fit(x_train, train["average_rating"]).predict(x_test)


def improvement_interval(test, base_pred, pred, n=2000):
    """95% bootstrap interval for the drop in MAE, resampling whole books, not editions."""
    y = test["average_rating"].to_numpy()
    gain = np.abs(y - base_pred) - np.abs(y - pred)
    grouped = test.assign(gain=gain).groupby("work_id")["gain"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(grouped), size=(n, len(grouped)))
    totals = grouped[picks].sum(axis=1)
    return [round(float(v), 4) for v in np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])]


def plot_errors(results, path):
    names = list(results)[::-1]
    values = [results[n]["mae"] for n in names]
    colors = ["#2a6f97" if n == names[0] else "#b8c4cc" for n in names]
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(names, values, color=colors, height=0.62)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlim(0, max(values) * 1.12)
    ax.set_xlabel("Mean absolute error on held-out books, in stars (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_predictions(y, pred, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pred, y, s=9, alpha=0.3, color="#2a6f97", linewidths=0)
    ax.plot([2.5, 5], [2.5, 5], color="#555555", lw=1, ls="--")
    ax.set(xlim=(2.5, 5), ylim=(2.5, 5), xlabel="Predicted rating", ylabel="Actual rating")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    df = load_books()
    train, test = split(df)
    y_train, y_test = train["average_rating"], test["average_rating"]
    by_work = GroupKFold(5, shuffle=True, random_state=SEED)

    cv = {n: cv_scores(make(), train, by_work, train["work_id"]) for n, make in CANDIDATES.items()}
    chosen = min(cv, key=lambda n: cv[n]["mae"])

    pred = CANDIDATES[chosen]().fit(train, y_train).predict(test)
    base = baseline().fit(train, y_train).predict(test)
    old = recipe_2022(train, test)
    seen = test["first_author"].isin(train["first_author"]).to_numpy()
    held_out = {
        "Always predict the median": scores(y_test, base),
        "2022 recipe (random forest)": scores(y_test, old),
        chosen: scores(y_test, pred),
    }

    everyone = load_books(min_ratings=1)
    everyone_cv = {
        "median": cv_scores(baseline(), everyone, by_work, everyone["work_id"]),
        "chosen": cv_scores(CANDIDATES[chosen](), everyone, by_work, everyone["work_id"]),
    }
    report = {
        "rows": {"train": len(train), "test": len(test), "books": int(df["work_id"].nunique())},
        "cross_validation_on_train": cv,
        "chosen": chosen,
        "held_out": held_out,
        "held_out_mae_improvement_95ci": improvement_interval(test, base, pred),
        "held_out_by_author": {
            "author in training data": {
                "rows": int(seen.sum()),
                "median": scores(y_test[seen], base[seen]),
                "chosen": scores(y_test[seen], pred[seen]),
            },
            "new author": {
                "rows": int((~seen).sum()),
                "median": scores(y_test[~seen], base[~seen]),
                "chosen": scores(y_test[~seen], pred[~seen]),
            },
        },
        "checks_on_train": {
            "random split, editions leak": cv_scores(
                CANDIDATES[chosen](), train, KFold(5, shuffle=True, random_state=SEED)
            ),
            "split by author": cv_scores(
                CANDIDATES[chosen](), train, by_work, train["first_author"]
            ),
            "blend plus rating and review counts": cv_scores(
                blend(ACTIVITY), train, by_work, train["work_id"]
            ),
        },
        "cv_including_books_with_1_to_9_ratings": everyone_cv,
    }
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_errors(held_out, REPORTS / "figures" / "held_out_error.png")
    plot_predictions(y_test, pred, REPORTS / "figures" / "predicted_vs_actual.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
