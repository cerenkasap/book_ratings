import pandas as pd
import pytest

from book_ratings.data import load_books, read_raw
from book_ratings.evaluate import split


@pytest.fixture(scope="module")
def books():
    return load_books()


def test_rows_with_a_comma_in_the_author_are_repaired():
    raw = read_raw().set_index("bookID")
    assert len(raw) == 11127  # pandas kept 11,123 and skipped 4
    assert raw.loc[12224, "authors"] == "Sam Bass Warner, Jr./Sam B. Warner"
    assert raw.loc[12224, "average_rating"] == 3.58
    assert raw.loc[12224, "publisher"] == "Harvard University Press"


def test_unrated_books_are_not_treated_as_zero_stars(books):
    assert books["average_rating"].min() > 0
    assert books["ratings_count"].min() >= 10


def test_series_and_volume_come_from_the_title(books):
    book = books.set_index("bookID").loc[1]
    assert (book["series"], book["volume"]) == ("Harry Potter", 6)
    assert book["first_author"] == "J.K. Rowling"


def test_no_book_is_in_both_train_and_test(books):
    train, test = split(books)
    assert len(train) + len(test) == len(books)
    assert not set(train["work_id"]) & set(test["work_id"])


def test_editions_share_a_work_id():
    from book_ratings.data import work_id

    df = pd.DataFrame(
        {
            "title": ["Dune (Dune  #1)", "Dune", "Dune Messiah"],
            "first_author": ["Frank Herbert"] * 3,
        }
    )
    ids = work_id(df)
    assert ids[0] == ids[1] != ids[2]
