"""Tests for src/model_monitoring.py."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from src import model_monitoring as mm


@pytest.fixture(scope="module")
def synth_probs():
    rng = np.random.default_rng(42)
    return rng.uniform(0, 1, 500)


@pytest.fixture(scope="module")
def synth_y(synth_probs):
    rng = np.random.default_rng(42)
    return pd.Series((synth_probs > 0.5).astype(int))


def test_psi_zero_for_identical_distributions(synth_probs):
    psi = mm.compute_psi(synth_probs, synth_probs)
    assert psi < 0.01


def test_psi_positive_for_different_distributions(synth_probs):
    shifted = np.clip(synth_probs + 0.4, 0, 1)
    psi = mm.compute_psi(synth_probs, shifted)
    assert psi > 0.1


def test_prediction_baseline_has_percentiles(synth_probs):
    b = mm._prediction_baseline(synth_probs)
    for key in ["mean", "std", "p5", "p50", "p95"]:
        assert key in b


def test_performance_baseline_has_auc(synth_probs, synth_y):
    b = mm._performance_baseline(synth_probs, synth_y)
    assert 0 <= b["auc"] <= 1
    assert 0 <= b["ks"] <= 1


def test_feature_baseline_covers_numeric_cols():
    df = pd.DataFrame({
        "tenure_months": [12, 24, 36],
        "monthly_charges": [50.0, 70.0, 90.0],
        "contract": ["Month-to-month", "One year", "Two year"],
    })
    b = mm._feature_baseline(df)
    assert "tenure_months" in b
    assert b["tenure_months"]["type"] == "numeric"


def test_psi_buckets_parameter(synth_probs):
    psi_5  = mm.compute_psi(synth_probs, synth_probs, n_buckets=5)
    psi_20 = mm.compute_psi(synth_probs, synth_probs, n_buckets=20)
    # Both should be near-zero for identical inputs
    assert psi_5 < 0.05
    assert psi_20 < 0.05


def test_gini_equals_2auc_minus_1(synth_probs, synth_y):
    b = mm._performance_baseline(synth_probs, synth_y)
    assert abs(b["gini"] - (2 * b["auc"] - 1)) < 1e-4
