"""Tests for the Wine Quality Prediction API.

Run from the repository root:
    pip install -r requirements.txt -r requirements-dev.txt
    pytest
"""
import os

import pytest

# main.py refuses to start without an API key, so set a test key before importing it.
TEST_KEY = "test-key"
os.environ["API_KEY"] = TEST_KEY

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)

# First row of the red wine dataset (rated 5, so "Bad Quality").
SAMPLE_WINE = {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.7,
    "citric_acid": 0.0,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
}


def predict(payload, key=TEST_KEY):
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post("/predict", json=payload, headers=headers)


def test_home_is_public():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_predict_without_key_is_rejected():
    assert predict(SAMPLE_WINE, key=None).status_code == 403


def test_predict_with_wrong_key_is_rejected():
    assert predict(SAMPLE_WINE, key="wrong-key").status_code == 403


def test_predict_returns_valid_prediction():
    response = predict(SAMPLE_WINE)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    expected = "Good Quality" if body["prediction"] == 1 else "Bad Quality"
    assert body["interpretation"] == expected


def test_known_low_quality_wine_is_classified_bad():
    body = predict(SAMPLE_WINE).json()
    assert body == {"prediction": 0, "interpretation": "Bad Quality"}


def test_missing_feature_is_rejected():
    payload = {k: v for k, v in SAMPLE_WINE.items() if k != "alcohol"}
    assert predict(payload).status_code == 422


@pytest.mark.parametrize("bad_value", ["not-a-number", None, [1, 2]])
def test_non_numeric_feature_is_rejected(bad_value):
    payload = {**SAMPLE_WINE, "pH": bad_value}
    assert predict(payload).status_code == 422
