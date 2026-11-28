"""Predict the holdout file with the @champion model.

Run from the repository root:
    PYTHONPATH=src python -m mp245.predict
"""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from mp245.features import FEATURES

TRACKING_URI = "sqlite:///mlflow.db"
OUTPUT_PATH = Path("predictions/holdout_predictions.csv")


def predict_holdout():
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"models:/{params['model']['name']}@champion")

    # Every holdout row must get a prediction, so no row-dropping cleaning here;
    # the 999 sentinel is handled inside the model pipeline.
    holdout = pd.read_csv(params["data"]["holdout_path"])
    predictions = model.predict(holdout[FEATURES]).clip(0, 100)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": holdout["record_id"], "prediction": predictions}).to_csv(
        OUTPUT_PATH, index=False
    )
    print(f"Wrote {len(holdout)} predictions to {OUTPUT_PATH}")


if __name__ == "__main__":
    predict_holdout()
