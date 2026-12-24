# Predicting Goodreads book ratings

[![tests](https://github.com/cerenkasap/book_ratings/actions/workflows/tests.yml/badge.svg)](https://github.com/cerenkasap/book_ratings/actions/workflows/tests.yml)

How well can you guess a book's average Goodreads rating from what is printed on it: title, author, publisher, language, length and year?

The demo lets you guess a book's rating and see if you beat the model.

![Guessing a book's rating in the demo](docs/demo.gif)

**Better than a constant guess, mostly when the author is already known.** On 2,096 held-out editions, the model's mean absolute error is **0.169 stars**, against 0.214 for always predicting the median (21% lower, R² 0.32).

![Error on held-out books](reports/figures/held_out_error.png)

## Results

| Held-out books | Rows | Median guess (MAE) | Model (MAE) | Model R² |
|---|---:|---:|---:|---:|
| All | 2,096 | 0.214 | **0.169** | 0.32 |
| Author also in training data | 1,507 | 0.207 | **0.147** | 0.45 |
| New author | 589 | 0.234 | **0.224** | 0.07 |

The 95% interval for the overall improvement is 0.039 to 0.051 stars. For an author the model has not seen, it is barely better than guessing. The API reports which case applies.

Models were compared by 5-fold cross-validation on the training set:

| Model | MAE | R² |
|---|---:|---:|
| Always predict the median | 0.215 | 0.00 |
| Author average | 0.188 | 0.19 |
| Ridge (metadata + title words) | 0.183 | 0.24 |
| Gradient boosting (metadata) | 0.178 | 0.27 |
| **Blend of ridge and boosting** | **0.174** | **0.31** |

All numbers come from [`reports/metrics.json`](reports/metrics.json).

## How it works

```mermaid
flowchart TD
    raw["data/books.csv<br/>11,127 editions"] --> clean["Clean: repair broken rows,<br/>drop unrated and rarely rated books"]
    clean --> features["Features: first author, series,<br/>volume, language, length, year"]

    features --> split{"80/20 split,<br/>editions kept together"}
    split -->|train| cv["Compare 5 models<br/>with cross-validation"]
    split -->|held out| test["Score the best model once<br/>against the baseline"]
    cv --> test
    test --> gate{"Quality gate"}
    gate -->|worse| stop["Stop: keep the<br/>released model"]
    gate -->|passes| release[("Versioned release:<br/>model, metrics, Docker image")]
    release -.->|error to beat, data profile| gate
    features -->|all clean rows| final["Fit the final blend:<br/>ridge + gradient boosting"]
    cv -.->|chosen model| final
    final --> gate
    release --> api["Flask app:<br/>demo page and POST /predict"]
    api --> live["Live metrics<br/>GET /metrics"]
```

## MLOps

| Need | How it works here |
|---|---|
| Retraining | [`release-model.yml`](.github/workflows/release-model.yml) retrains when data, code or dependencies change on `master`, or on request |
| Quality gate | [`gate.py`](book_ratings/gate.py) stops the release if the error is not at least 15% below the median guess, if new authors do worse than the median guess, or if the error rises clearly above the released model's |
| Versioning | Each [release](https://github.com/cerenkasap/book_ratings/releases) holds the model, its metrics, its data profile and the hash of its data, with a matching Docker image for Intel and ARM |
| Rollback | `deploy/deploy.sh DOMAIN model-v3` runs an earlier version. `GET /health` shows which one is live |
| Data drift | [`drift.py`](book_ratings/drift.py) compares new books with the training data. It also estimates the error to expect from the share of known authors, because that matters most here |
| Live monitoring | `GET /metrics` reports request times, predicted ratings and how many authors were new, in the Prometheus format |

Pull requests run the same build, gate and drift check, so a worse model is caught before it is merged.

**Choices and limits**

- The gate allows the error to rise by 0.006 stars, about two standard errors on this test set, so noise alone rarely blocks a release.
- If the data changes, the held-out books change too, so the comparison with the released model is only approximate.
- A new release is not deployed automatically, and nothing collects the live metrics yet.
- The demo's 48 books are a random sample of popular held-out books. Their predictions come from the model fitted without them. The released model is then fitted on every clean row.

## What changed since the 2022 version

The first version of this project reported a random forest with an MAE of 0.21. Going back to it, I found that:

- **There was no baseline.** Always predicting the median scored 0.225 on the same test set, so 0.21 was a small gain. Test R² was -0.02, against 0.89 on training data.
- **Missing ratings were treated as scores.** 25 books show a rating of 0.00 because nobody has rated them. Books with a handful of ratings are nearly as unreliable. Scoring the same kind of forest only on books with at least 10 ratings raises its R² from -0.02 to 0.15.
- **Text was encoded as arbitrary numbers.** Authors, titles and publishers became alphabetical IDs, and the book ID was a feature too.
- **Rows were lost.** Four rows with a comma in the author name were skipped, and 217 books of 1,000 pages or more were dropped as outliers. They are now kept.

The original notebooks are in [`notebooks/2022`](notebooks/2022), as they were run. Their file paths point to the old layout.

## Design choices

- **Editions stay together.** The data has several editions of many books. All editions of a book go to the same side of the split. A random split gives a more flattering error (0.168 against 0.174 in cross-validation).
- **No popularity features.** Rating and review counts would improve the MAE slightly (0.170 against 0.174). They are left out because anyone who can see the counts can also see the rating.
- **Cross-fitted target encoding.** Authors, publishers and series are encoded by their average rating, and a training row never contributes to its own encoding.
- **At least 10 ratings.** This leaves 10,452 of 11,127 rows. With every rated book included, the cross-validated MAE is 0.179, against 0.223 for the median.

## Limits

- Predictions stay close to 4 stars, as most ratings do. The model misses books that readers disliked.
- An average rating says how a book's own readers scored it. It is not a personal recommendation.
- Editions are matched by title and first author, so some, such as translations, will be missed.

## Run it

Needs Python 3.12 or newer.

```bash
pip install -r requirements-dev.txt
python -m book_ratings.evaluate   # rebuild the metrics and charts
python -m book_ratings.train      # test and save the model
python -m book_ratings.gate       # check it against the release limits
python -m book_ratings.drift      # compare a CSV with its training data
flask --app book_ratings.app run  # demo at localhost:5000
```

```bash
curl -X POST localhost:5000/predict -H "Content-Type: application/json" -d '{
  "title": "The Fellowship of the Ring (The Lord of the Rings  #1)",
  "authors": "J.R.R. Tolkien",
  "publisher": "Houghton Mifflin Harcourt",
  "language_code": "eng",
  "num_pages": 398,
  "publication_year": 2003
}'
```

```json
{"author_in_training_data": true, "predicted_rating": 4.36, "typical_error": 0.1474, "typical_rating": 3.96}
```

The saved model is trained on every clean row, this book included, so the example shows the format and not the accuracy.

To use Docker, run `docker build -t book-ratings .` and then `docker run -p 8000:8000 book-ratings`. The image trains the model while it builds.

[`deploy/deploy.sh`](deploy/deploy.sh) puts a release online on a server that already runs [Book Finder](https://github.com/cerenkasap/book-finder), sharing its HTTPS proxy. Run the tests with `pytest`.

## Layout

| Path | Contents |
|---|---|
| `book_ratings/data.py` | Loading, cleaning and features |
| `book_ratings/models.py` | Baselines and candidate models |
| `book_ratings/evaluate.py` | Model selection, held-out test, charts |
| `book_ratings/train.py`, `gate.py`, `drift.py` | Final model, release gate and drift check |
| `book_ratings/app.py`, `static/` | Flask API and demo page |
| `scripts/`, `deploy/` | Image build and check, and server setup |
| `data/books.csv` | [Goodreads-books dataset from Kaggle](https://www.kaggle.com/jealousleopard/goodreadsbooks) |

The code is under the [MIT license](LICENSE). The data belongs to its source; see the Kaggle page for its terms.
