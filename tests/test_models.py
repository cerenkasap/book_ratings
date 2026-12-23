import pytest
from sklearn.metrics import mean_absolute_error

from book_ratings.data import load_books
from book_ratings.evaluate import split
from book_ratings.models import ACTIVITY, baseline, blend


@pytest.fixture(scope="module")
def parts():
    return split(load_books())


def test_blend_clearly_beats_the_baseline(parts):
    train, test = parts
    y = test["average_rating"]
    errors = [
        mean_absolute_error(y, make().fit(train, train["average_rating"]).predict(test))
        for make in (baseline, blend)
    ]
    assert errors[1] < 0.9 * errors[0]


def test_model_does_not_use_ids_counts_or_the_target(parts):
    train, test = parts
    model = blend().fit(train, train["average_rating"])
    hidden = test.drop(columns=["bookID", "isbn", "isbn13", "average_rating", *ACTIVITY])
    assert (model.predict(hidden) == model.predict(test)).all()
