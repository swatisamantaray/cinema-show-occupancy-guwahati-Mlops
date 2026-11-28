"""Feature preparation shared by training, holdout prediction and the API."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "ticket_price_rs",
    "days_since_release",
    "star_rating",
    "show_hour",
    "screen_seats",
    "distance_to_metro_km",
]
CATEGORICAL_FEATURES = ["language", "location"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SENTINEL_COLUMN = "show_hour"
SENTINEL_VALUE = 999


def replace_sentinel(df):
    """Turn the 999 show_hour sentinel into NaN so the imputer fills it.

    Lives inside the model pipeline, so raw rows (holdout file, API requests)
    get the same treatment as the cleaned training data.
    """
    df = pd.DataFrame(df).copy()
    if SENTINEL_COLUMN in df.columns:
        df[SENTINEL_COLUMN] = df[SENTINEL_COLUMN].astype(float)
        df.loc[df[SENTINEL_COLUMN] == SENTINEL_VALUE, SENTINEL_COLUMN] = np.nan
    return df


def build_preprocessor(scale_numeric=True):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    columns = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        [
            ("sentinel", FunctionTransformer(replace_sentinel)),
            ("columns", columns),
        ]
    )


def build_pipeline(regressor, scale_numeric=True):
    return Pipeline(
        [
            ("preprocess", build_preprocessor(scale_numeric)),
            ("model", regressor),
        ]
    )
