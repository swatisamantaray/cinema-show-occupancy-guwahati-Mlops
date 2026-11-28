from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from mp245.features import FEATURES, build_pipeline, replace_sentinel
from mp245.train import time_split

MODEL_PATH = Path("models/model.joblib")


def sample_rows():
    return pd.DataFrame({
        "ticket_price_rs": [250, 400, 150, 300],
        "days_since_release": [3, 20, 35, 10],
        "star_rating": [4.2, 3.0, 2.1, 3.8],
        "show_hour": [18, 999, 12, 21],
        "screen_seats": [200, 150, 300, 120],
        "distance_to_metro_km": [1.2, 3.4, 0.5, 2.2],
        "language": ["hindi", "english", "regional", "hindi"],
        "location": ["Mall", "Highway", "City Centre", "Mall"],
    })


def test_replace_sentinel_turns_999_into_nan():
    result = replace_sentinel(sample_rows())

    assert np.isnan(result.loc[1, "show_hour"])
    assert result.loc[0, "show_hour"] == 18


def test_pipeline_handles_sentinel_and_unknown_category():
    rows = sample_rows()
    pipeline = build_pipeline(Ridge())
    pipeline.fit(rows[FEATURES], [60, 40, 30, 70])

    new_row = rows.head(1).copy()
    new_row["show_hour"] = 999
    new_row["language"] = "bengali"

    prediction = pipeline.predict(new_row[FEATURES])

    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])


def test_time_split_keeps_newest_rows_for_validation():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10).astype(str)[::-1],
                       "value": range(10)})

    fit_part, val_part = time_split(df, "date", 0.2)

    assert len(val_part) == 2
    assert fit_part["date"].max() < val_part["date"].min()


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run mp245.train first")
def test_saved_model_predicts_sensible_occupancy():
    model = joblib.load(MODEL_PATH)

    predictions = model.predict(sample_rows()[FEATURES])

    assert predictions.shape == (4,)
    assert np.all(predictions > -10) and np.all(predictions < 110)
