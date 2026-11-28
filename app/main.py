"""MP245 prediction service: POST /predict and GET /health.

Run locally from the repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import logging
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from pythonjsonlogger.json import JsonFormatter

ROOT = Path(__file__).resolve().parents[1]
# The saved pipeline references mp245.features, so src/ must be importable.
sys.path.insert(0, str(ROOT / "src"))

from mp245.features import FEATURES  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")


def build_logger():
    logger = logging.getLogger("mp245")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)  # stdout only, never a file
        handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    return logger


logger = build_logger()


class ShowRequest(BaseModel):
    """Exactly the fields in PROBLEM.md section 5, with the client's two rules."""

    model_config = ConfigDict(extra="forbid")

    ticket_price_rs: float = Field(..., gt=0, le=800, description="Rule 1: above 800 is impossible")
    days_since_release: float = Field(..., ge=0)
    star_rating: float = Field(..., ge=0, le=5)
    show_hour: float = Field(..., ge=0)
    screen_seats: int = Field(..., ge=40, description="Rule 2: below 40 is a typing mistake")
    distance_to_metro_km: float = Field(..., ge=0)
    language: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    occupancy_pct: float
    model_version: str


app = FastAPI(title="MP245 Cinema Show Occupancy (Guwahati)", version="1.0")
app.state.model = None


def get_model():
    if app.state.model is None:
        app.state.model = joblib.load(MODEL_PATH)
        logger.info("model loaded", extra={"model_path": str(MODEL_PATH)})
    return app.state.model


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ShowRequest):
    row = pd.DataFrame([request.model_dump()])[FEATURES]
    prediction = float(get_model().predict(row)[0])
    prediction = min(max(prediction, 0.0), 100.0)

    # No personal details exist in this request; log the show features + result.
    logger.info(
        "prediction",
        extra={
            "event": "prediction",
            "model_version": MODEL_VERSION,
            "location": request.location,
            "language": request.language,
            "show_hour": request.show_hour,
            "prediction": round(prediction, 3),
        },
    )
    return PredictionResponse(occupancy_pct=prediction, model_version=MODEL_VERSION)
