"""API tests. They build a tiny model in memory, so CI needs no CSVs or model file."""

import json
import logging

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from app.main import app, logger
from mp245.features import FEATURES, build_pipeline

VALID = {
    "ticket_price_rs": 300,
    "days_since_release": 10,
    "star_rating": 3.5,
    "show_hour": 18,
    "screen_seats": 200,
    "distance_to_metro_km": 1.5,
    "language": "hindi",
    "location": "Mall",
}


@pytest.fixture
def client():
    rows = pd.DataFrame([
        {**VALID},
        {**VALID, "ticket_price_rs": 150, "language": "english", "location": "Highway"},
        {**VALID, "star_rating": 4.8, "language": "regional", "location": "City Centre"},
        {**VALID, "show_hour": 999, "screen_seats": 120},
    ])
    model = build_pipeline(Ridge())
    model.fit(rows[FEATURES], [60, 35, 80, 50])

    app.state.model = model
    yield TestClient(app)
    app.state.model = None


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_occupancy(client):
    response = client.post("/predict", json=VALID)

    assert response.status_code == 200
    assert 0 <= response.json()["occupancy_pct"] <= 100


def test_rule_1_ticket_price_above_800_rejected(client):
    assert client.post("/predict", json={**VALID, "ticket_price_rs": 801}).status_code == 422
    assert client.post("/predict", json={**VALID, "ticket_price_rs": 800}).status_code == 200


def test_rule_2_screen_seats_below_40_rejected(client):
    assert client.post("/predict", json={**VALID, "screen_seats": 39}).status_code == 422
    assert client.post("/predict", json={**VALID, "screen_seats": 40}).status_code == 200


def test_missing_or_extra_field_rejected(client):
    missing = {k: v for k, v in VALID.items() if k != "location"}

    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json={**VALID, "customer_name": "x"}).status_code == 422


def test_prediction_logged_as_one_json_line_to_stdout(client):
    handler = logger.handlers[0]
    lines = []
    original_emit = handler.emit
    handler.emit = lambda record: lines.append(handler.format(record))
    try:
        client.post("/predict", json=VALID)
    finally:
        handler.emit = original_emit

    record = json.loads(lines[-1])

    assert isinstance(handler, logging.StreamHandler)
    assert not isinstance(handler, logging.FileHandler)  # screen only, never a file
    assert record["event"] == "prediction"
    assert "prediction" in record
    assert record["levelname"] == logging.getLevelName(logging.INFO)
