"""Tests for src/model_calibration.py."""
from __future__ import annotations
import numpy as np
import pytest
from src import model_calibration as mc, model_training as mt, feature_engineering as fe


@pytest.fixture(scope="module")
def model_probs(df=None):
    from src import model_training as mt_
    df_ = mt_.load_modelling_data()
    X, y = fe.get_feature_matrix(df_)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt_.get_models(y_train)
    pipes  = mt_.fit_models(models, X_train, y_train)
    return {
        name: (y_test.values, pipe.predict_proba(X_test)[:, 1])
        for name, pipe in pipes.items()
    }


def test_brier_score_range(model_probs):
    for name, (y_true, y_prob) in model_probs.items():
        m = mc.calibration_metrics(y_true, y_prob)
        assert 0.0 < m["brier_score"] < 0.5


def test_ece_non_negative(model_probs):
    for name, (y_true, y_prob) in model_probs.items():
        m = mc.calibration_metrics(y_true, y_prob)
        assert m["ece"] >= 0


def test_mce_ge_ece(model_probs):
    for name, (y_true, y_prob) in model_probs.items():
        m = mc.calibration_metrics(y_true, y_prob)
        assert m["mce"] >= m["ece"]


def test_compare_models_has_all_models(model_probs):
    comparison = mc.compare_models(model_probs)
    assert len(comparison) == len(model_probs)


def test_comparison_sorted_by_brier(model_probs):
    comparison = mc.compare_models(model_probs)
    assert comparison["brier_score"].is_monotonic_increasing


def test_brier_better_than_chance(model_probs):
    """Models should beat naive baseline (all predict mean base rate)."""
    for name, (y_true, y_prob) in model_probs.items():
        base_rate = y_true.mean()
        naive_brier = base_rate * (1 - base_rate)
        m = mc.calibration_metrics(y_true, y_prob)
        assert m["brier_score"] < naive_brier


def test_logistic_regression_well_calibrated(model_probs):
    """Logistic regression is typically the best-calibrated model."""
    lr_name = next((n for n in model_probs if "Logistic" in n and "balanced" not in n), None)
    if lr_name is None:
        pytest.skip("Logistic Regression model not found")
    m = mc.calibration_metrics(*model_probs[lr_name])
    assert m["ece"] < 0.10
