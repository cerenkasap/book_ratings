from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

SEED = 0


def split(df):
    """80/20 split that keeps all editions of a book on the same side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(df, groups=df["work_id"]))
    return df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True)


def scores(y, pred):
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 4),
        "rmse": round(float(root_mean_squared_error(y, pred)), 4),
        "r2": round(float(r2_score(y, pred)), 4),
    }
