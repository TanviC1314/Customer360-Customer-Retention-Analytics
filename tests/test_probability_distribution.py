"""Tests for src/probability_distribution.py."""
from __future__ import annotations
import numpy as np
import pytest
from src import probability_distribution as pd_mod, model_training as mt, feature_engineering as fe


@pytest.fixture(scope="module")
def probs_arr():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    best = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    return best.predict_proba(X)[:, 1]


def test_bimodality_above_threshold(probs_arr):
    bc = pd_mod.bimodality_coefficient(probs_arr)
    assert bc > 0.555  # model produces bimodal distribution


def test_uncertainty_zones_sum_to_100(probs_arr):
    u = pd_mod.uncertainty_zone(probs_arr)
    total = u["confident_low_pct"] + u["grey_zone_pct"] + u["confident_high_pct"]
    assert abs(total - 100.0) < 0.5


def test_grey_zone_non_trivial(probs_arr):
    u = pd_mod.uncertainty_zone(probs_arr)
    assert u["grey_zone_pct"] > 10  # expect some ambiguous customers


def test_bootstrap_ci_contains_mean(probs_arr):
    ci = pd_mod.bootstrap_mean_ci(probs_arr)
    assert ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"]


def test_bootstrap_ci_width_reasonable(probs_arr):
    ci = pd_mod.bootstrap_mean_ci(probs_arr)
    width = ci["ci_upper"] - ci["ci_lower"]
    assert 0 < width < 0.05  # tight CI from large sample


def test_contract_table_sorted(probs_arr):
    df = mt.load_modelling_data()
    scored = df.copy().reset_index(drop=True)
    scored["churn_probability"] = probs_arr
    tbl = pd_mod.distribution_by_contract(scored)
    assert tbl["mean_prob"].is_monotonic_decreasing


def test_decile_calibration_has_10_rows(probs_arr):
    df = mt.load_modelling_data()
    scored = df.copy().reset_index(drop=True)
    scored["churn_probability"] = probs_arr
    cal = pd_mod.decile_calibration(scored)
    assert len(cal) == 10
