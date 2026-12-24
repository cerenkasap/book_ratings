import copy

import numpy as np
import pytest

from book_ratings.data import load_books
from book_ratings.drift import build_profile, check, expected_error, psi
from book_ratings.gate import failures
from book_ratings.models import blend
from book_ratings.splits import split

GOOD = {
    "held_out": {"model": {"mae": 0.169}, "median": {"mae": 0.214}},
    "held_out_by_author": {"new_author": {"model": {"mae": 0.224}, "median": {"mae": 0.234}}},
}


def changed(mae=0.169, new_author=0.224):
    metrics = copy.deepcopy(GOOD)
    metrics["held_out"]["model"]["mae"] = mae
    metrics["held_out_by_author"]["new_author"]["model"]["mae"] = new_author
    return metrics


def test_gate_passes_a_first_equal_or_slightly_different_model():
    assert failures(GOOD) == []
    assert failures(GOOD, GOOD) == []
    assert failures(changed(mae=0.174), GOOD) == []


@pytest.mark.parametrize(
    ("candidate", "released", "reason"),
    [
        (changed(mae=0.19), None, "below the median guess"),
        (changed(new_author=0.24), None, "new authors"),
        (changed(mae=0.178), GOOD, "MAE rose"),
    ],
)
def test_gate_blocks_a_worse_model(candidate, released, reason):
    problems = failures(candidate, released)
    assert len(problems) == 1
    assert reason in problems[0]


@pytest.fixture(scope="module")
def monitored():
    train, new = split(load_books())
    model = blend().fit(train, train["average_rating"])
    return build_profile(train, model.predict(train)), model, train, new


def test_same_data_has_no_drift(monitored):
    profile, model, train, _ = monitored
    assert max(check(train, model.predict(train), profile)["psi"].values()) == 0


def test_similar_books_do_not_alert(monitored):
    profile, model, _, new = monitored
    assert check(new, model.predict(new), profile)["status"] != "alert"


@pytest.mark.parametrize(("column", "value"), [("publication_year", 2025), ("language", "spa")])
def test_shifted_books_alert(monitored, column, value):
    profile, model, _, new = monitored
    shifted = new.assign(**{column: value})
    report = check(shifted, model.predict(shifted), profile)
    assert report["status"] == "alert"
    assert report["psi"][column] > 0.25


def test_psi_handles_categories_missing_on_one_side():
    assert np.isfinite(psi({"a": 1.0}, {"b": 1.0}))


def test_expected_error_rises_with_new_authors(monitored):
    _, _, train, _ = monitored
    bundle = {
        "authors": set(train["first_author"]),
        "typical_error": {"known_author": 0.15, "new_author": 0.22},
    }
    assert expected_error(train, bundle)["expected_mae"] == 0.15
    assert expected_error(train.assign(first_author="New"), bundle)["expected_mae"] == 0.22
