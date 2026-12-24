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
    folder = tmp_path_factory.mktemp("models")
    train(folder)
    return create_app(folder).test_client()


def test_health(client):
    health = client.get("/health").json
    assert health["status"] == "ok"
    assert health["version"] == "local"


def test_demo_page_and_its_files_load(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "Can you beat the model?" in page.text
    for path in ("/static/demo.js", "/static/demo.css"):
        assert client.get(path).status_code == 200


def test_demo_books_mix_known_and_new_authors(client):
    books = client.get("/demo.json").json["books"]
    assert len(books) == len({book["title"] for book in books}) == 48
    assert 0 < sum(not book["known_author"] for book in books) < 24


def test_metrics_count_predictions_by_author(client):
    client.post("/predict", json={**BOOK, "authors": "Nobody Known"})
    assert 'book_ratings_predictions_total{author="new"}' in client.get("/metrics").text


def test_prediction(client):
    response = client.post("/predict", json=BOOK)
    assert response.status_code == 200
    assert 1 <= response.json["predicted_rating"] <= 5
    assert response.json["author_in_training_data"] is True


def test_new_author_is_flagged(client):
    response = client.post("/predict", json={**BOOK, "authors": "Nobody Known"})
    assert response.status_code == 200
    assert response.json["author_in_training_data"] is False
    known = client.post("/predict", json=BOOK).json
    assert response.json["typical_error"] > known["typical_error"]


@pytest.mark.parametrize(
    "change",
    [
        {"num_pages": "398"},
        {"num_pages": 0},
        {"num_pages": True},
        {"title": " "},
        {"title": "x" * 301},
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
