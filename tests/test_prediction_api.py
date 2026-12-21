"""Tests for src/prediction_api.py — no Flask or HTTP required."""
from __future__ import annotations
import pytest
from src import prediction_api as api


def test_predict_empty_list():
    result = api.predict([])
    assert result["predictions"] == []
    assert result["threshold"] == 0.5


def test_predict_returns_expected_keys():
    # Use a minimal customer dict; missing fields get filled by feature engineering
    customer = {
        "tenure_months": 12,
        "contract": "Month-to-month",
        "monthly_charges": 65.0,
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 0,
        "gender": "Male",
        "partner": "No",
        "dependents": "No",
        "phone_service": "Yes",
        "multiple_lines": "No",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "total_charges": 780.0,
        "churn": "No",
    }
    result = api.predict([customer])
    assert len(result["predictions"]) == 1
    pred = result["predictions"][0]
    assert "churn_probability" in pred
    assert "churn_flag" in pred
    assert "risk_band" in pred


def test_churn_probability_between_0_and_1():
    customer = {
        "tenure_months": 1,
        "contract": "Month-to-month",
        "monthly_charges": 90.0,
        "internet_service": "Fiber optic",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 1,
        "gender": "Female",
        "partner": "No",
        "dependents": "No",
        "phone_service": "Yes",
        "multiple_lines": "Yes",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "total_charges": 90.0,
        "churn": "No",
    }
    result = api.predict([customer])
    prob = result["predictions"][0]["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_risk_band_values():
    result = api.predict([{
        "tenure_months": 60,
        "contract": "Two year",
        "monthly_charges": 50.0,
        "internet_service": "DSL",
        "payment_method": "Bank transfer (automatic)",
        "paperless_billing": "No",
        "senior_citizen": 0,
        "gender": "Male",
        "partner": "Yes",
        "dependents": "Yes",
        "phone_service": "Yes",
        "multiple_lines": "No",
        "online_security": "Yes",
        "online_backup": "Yes",
        "device_protection": "Yes",
        "tech_support": "Yes",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "total_charges": 3000.0,
        "churn": "No",
    }])
    band = result["predictions"][0]["risk_band"]
    assert band in {"Low", "Medium", "High"}


def test_predict_multiple_customers():
    customers = [
        {"tenure_months": 1, "contract": "Month-to-month",
         "monthly_charges": 90.0, "internet_service": "Fiber optic",
         "payment_method": "Electronic check", "paperless_billing": "Yes",
         "senior_citizen": 0, "gender": "Male", "partner": "No", "dependents": "No",
         "phone_service": "Yes", "multiple_lines": "No", "online_security": "No",
         "online_backup": "No", "device_protection": "No", "tech_support": "No",
         "streaming_tv": "No", "streaming_movies": "No", "total_charges": 90.0, "churn": "No"},
        {"tenure_months": 60, "contract": "Two year",
         "monthly_charges": 50.0, "internet_service": "DSL",
         "payment_method": "Bank transfer (automatic)", "paperless_billing": "No",
         "senior_citizen": 0, "gender": "Female", "partner": "Yes", "dependents": "Yes",
         "phone_service": "Yes", "multiple_lines": "No", "online_security": "Yes",
         "online_backup": "Yes", "device_protection": "Yes", "tech_support": "Yes",
         "streaming_tv": "No", "streaming_movies": "No", "total_charges": 3000.0, "churn": "No"},
    ]
    result = api.predict(customers)
    assert len(result["predictions"]) == 2
    p0 = result["predictions"][0]["churn_probability"]
    p1 = result["predictions"][1]["churn_probability"]
    assert p0 > p1  # new fiber+e-check > long-term 2yr+autopay


def test_model_name_in_result():
    result = api.predict([])
    assert "model" in result
