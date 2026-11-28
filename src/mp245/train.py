"""Part B: train v1 with MLflow tracking, register the best model as champion.

Run from the repository root:
    PYTHONPATH=src python -m mp245.train
"""

import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from mp245.clean import clean
from mp245.features import FEATURES, build_pipeline

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_PATH = Path("models/model.joblib")
FINDINGS_PATH = Path("reports/findings.yaml")
VALIDATION_FRACTION = 0.2


def load_params(path="params.yaml"):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def sha256_of(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def candidate_models(random_state):
    """The settings we compare. Each one becomes an MLflow run."""
    return {
        "ridge_alpha_1": (Ridge(alpha=1.0), True),
        "random_forest_300": (
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=-1
            ),
            False,
        ),
        "gbr_shallow": (
            GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=3, random_state=random_state
            ),
            False,
        ),
        "gbr_deeper": (
            GradientBoostingRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=4,
                subsample=0.8, random_state=random_state,
            ),
            False,
        ),
    }


def time_split(df, date_column, fraction):
    """Oldest rows train, newest rows validate, like the real deployment."""
    ordered = df.sort_values(date_column).reset_index(drop=True)
    cut = int(len(ordered) * (1 - fraction))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def train_v1():
    params = load_params()
    target = params["target"]
    date_column = params["date_column"]
    random_state = params["model"]["random_state"]
    model_name = params["model"]["name"]
    experiment_name = params["model"]["experiment_name"]
    train_path = params["data"]["train_path"]

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    if client.search_registered_models(f"name='{model_name}'"):
        raise SystemExit(
            f"Model '{model_name}' is already registered in mlflow.db. "
            "Version 1 must be v1, so delete mlflow.db and mlruns/ before re-running."
        )

    mlflow.set_experiment(experiment_name)
    data_sha = sha256_of(train_path)

    train = clean(pd.read_csv(train_path))
    fit_part, val_part = time_split(train, date_column, VALIDATION_FRACTION)

    results = []
    for run_name, (regressor, scale) in candidate_models(random_state).items():
        with mlflow.start_run(run_name=run_name) as run:
            pipeline = build_pipeline(regressor, scale_numeric=scale)
            pipeline.fit(fit_part[FEATURES], fit_part[target])
            mae_val = mean_absolute_error(val_part[target], pipeline.predict(val_part[FEATURES]))

            # Refit on all cleaned training data: this is the model v1 ships with.
            pipeline.fit(train[FEATURES], train[target])
            mae_train = mean_absolute_error(train[target], pipeline.predict(train[FEATURES]))

            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_type", type(regressor).__name__)
            mlflow.log_params({f"model__{k}": v for k, v in regressor.get_params().items()})
            mlflow.log_param("validation_fraction", VALIDATION_FRACTION)
            mlflow.log_metric("mae_val", mae_val)
            mlflow.log_metric("mae_train", mae_train)

            info = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
                input_example=train[FEATURES].head(3),
            )

            results.append((mae_val, run_name, run.info.run_id, info.model_uri, pipeline))
            print(f"{run_name:20s} mae_val={mae_val:.3f}  mae_train={mae_train:.3f}")

    best_mae, best_name, best_run_id, best_uri, best_pipeline = min(results, key=lambda r: r[0])
    print(f"\nBest: {best_name} (mae_val={best_mae:.3f}, run {best_run_id})")

    version = mlflow.register_model(best_uri, model_name).version
    client.set_registered_model_alias(model_name, "champion", version)
    print(f"Registered '{model_name}' version {version} with alias 'champion'")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")

    with open(FINDINGS_PATH, "r") as file:
        findings = yaml.safe_load(file)
    findings["tracking"] = {
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "registered_model_name": model_name,
        "champion_version": int(version),
    }
    with open(FINDINGS_PATH, "w") as file:
        yaml.safe_dump(findings, file, sort_keys=False)
    print(f"Updated tracking section of {FINDINGS_PATH}")


if __name__ == "__main__":
    train_v1()
