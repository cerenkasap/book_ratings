import pytest

from book_ratings.app import create_app
from book_ratings.train import main as train

BOOK = {
    "title": "The Fellowship of the Ring (The Lord of the Rings  #1)",
    "authors": "J.R.R. Tolkien",
    "publisher": "Houghton Mifflin Harcourt",
    "language_code": "eng",
    "num_pages": 398,
    "publication_year": 2003,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    train(path)
    return create_app(path).test_client()


def test_health(client):
    assert client.get("/health").json == {"status": "ok"}


def test_prediction(client):
    response = client.post("/predict", json=BOOK)
    assert response.status_code == 200
    assert 1 <= response.json["predicted_rating"] <= 5
    assert response.json["author_in_training_data"] is True


def test_new_author_is_flagged(client):
    response = client.post("/predict", json={**BOOK, "authors": "Nobody Known"})
    assert response.status_code == 200
    assert response.json["author_in_training_data"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"num_pages": "398"},
        {"num_pages": 0},
        {"num_pages": True},
        {"title": " "},
        {"authors": None},
    ],
)
def test_bad_values_are_rejected(client, change):
    response = client.post("/predict", json={**BOOK, **change})
    assert response.status_code == 400
    assert next(iter(change)) in response.json["errors"][0]


def test_missing_field_and_non_json_are_rejected(client):
    assert client.post("/predict", json={"title": "Dune"}).status_code == 400
    assert client.post("/predict", data="hello").status_code == 400
