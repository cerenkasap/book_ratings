"""Load the Goodreads CSV and turn it into one clean row per edition."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "books.csv"
MIN_RATINGS = 10  # below this, an "average rating" is mostly noise
ENGLISH_CODES = {"en-us": "eng", "en-gb": "eng", "en-ca": "eng"}


def read_raw(path=DATA_PATH):
    """Read every row, repairing the ones with an unquoted comma in the author field.

    pandas skips those rows ("expected 12 fields, saw 13"), which is how the 2022 version
    lost them. Only the authors column is affected, so the extra pieces are joined back.
    """
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = [name.strip() for name in next(reader)]
        rows = []
        for row in reader:
            extra = len(row) - len(header)
            if extra > 0:
                row = row[:2] + [",".join(row[2 : 3 + extra])] + row[3 + extra :]
            rows.append(row)
    df = pd.DataFrame(rows, columns=header)
    for col in ["bookID", "average_rating", "num_pages", "ratings_count", "text_reviews_count"]:
        df[col] = pd.to_numeric(df[col])
    # Two dates do not exist (31 November, 31 June), so take the year from the text.
    df["publication_year"] = df["publication_date"].str[-4:].astype(int)
    return df


def add_features(df):
    """Add model features. Needs only facts printed on the book, so the API can call it too."""
    df = df.copy()
    df["first_author"] = df["authors"].str.split("/").str[0].str.split().str.join(" ")
    df["n_contributors"] = df["authors"].str.count("/") + 1
    # "Title (Series Name  #3)" -> series "Series Name", volume 3
    df["series"] = (
        df["title"].str.extract(r"\(([^()#]*?),?\s*#")[0].fillna("none").str.strip()
    )
    volume = pd.to_numeric(df["title"].str.extract(r"#(\d+)")[0])
    df["volume"] = volume.fillna(0).clip(upper=50)
    df["language"] = df["language_code"].str.lower().replace(ENGLISH_CODES)
    df["log_pages"] = np.log1p(df["num_pages"])
    return df


def work_id(df):
    """Key shared by editions of the same book: short title plus first author."""
    title = (
        df["title"]
        .str.lower()
        .str.replace(r"\(.*?\)", "", regex=True)
        .str.split(":")
        .str[0]
        .str.replace(r"[^\w ]", "", regex=True)
        .str.split()
        .str.join(" ")
    )
    return title + "|" + df["first_author"].str.lower()


def load_books(path=DATA_PATH, min_ratings=MIN_RATINGS):
    """Clean rows with a usable target.

    A rating of 0.00 means nobody has rated the book, so it is missing, not a score of zero.
    """
    df = read_raw(path)
    usable = (
        (df["average_rating"] > 0)
        & (df["ratings_count"] >= min_ratings)
        & (df["authors"] != "NOT A BOOK")
    )
    df = add_features(df[usable].reset_index(drop=True))
    df["work_id"] = work_id(df)
    return df
