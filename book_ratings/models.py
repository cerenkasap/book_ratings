"""Candidate models. All of them take the data frame from ``data.add_features``."""

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

CATEGORICAL = ["first_author", "publisher", "series", "language"]
# Known before anyone has read the book.
NUMERIC = ["log_pages", "publication_year", "n_contributors", "volume"]
# Only known once people have rated it, when the average is known too. Ablation only.
ACTIVITY = ["ratings_count", "text_reviews_count"]


def _target_encoder():
    # Cross-fitted: a training row's own rating never feeds its own encoding.
    return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=0))


def author_average():
    """The simplest useful idea: a shrunken average of the author's other books."""
    encode = make_column_transformer((_target_encoder(), ["first_author"]))
    return make_pipeline(encode, LinearRegression())


def ridge(extra=()):
    columns = make_column_transformer(
        (StandardScaler(), NUMERIC),
        (
            make_pipeline(FunctionTransformer(np.log1p), StandardScaler()),
            list(extra),
        ),
        (OneHotEncoder(handle_unknown="ignore", min_frequency=2), CATEGORICAL),
        (TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True), "title"),
    )
    return make_pipeline(columns, Ridge(alpha=3))


def boosting(extra=()):
    columns = make_column_transformer(
        (_target_encoder(), CATEGORICAL), ("passthrough", NUMERIC + list(extra))
    )
    trees = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=250, min_samples_leaf=20, l2_regularization=1, random_state=0
    )
    return make_pipeline(columns, trees)


def blend(extra=()):
    return VotingRegressor([("ridge", ridge(extra)), ("boosting", boosting(extra))])


def baseline():
    return DummyRegressor(strategy="median")  # the constant that minimises MAE


CANDIDATES = {
    "Always predict the median": baseline,
    "Author average": author_average,
    "Ridge (metadata + title words)": ridge,
    "Gradient boosting (metadata)": boosting,
    "Blend of ridge and boosting": blend,
}
