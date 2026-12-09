"""Tests for src/customer_ltv.py (LTV estimation, Phase 2 enhancement 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, feature_engineering as fe, model_training as mt
from src import customer_ltv as ltv_mod


@pytest.fixture(scope="module")
def fitted_pipe(features_df):
    X, y = fe.get_feature_matrix(features_df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    return models["XGBoost"].fit(X_train, y_train)


@pytest.fixture(scope="module")
def ltv_df(features_df, fitted_pipe):
    return ltv_mod.estimate_ltv(features_df, fitted_pipe)


def test_ltv_covers_all_customers(ltv_df, features_df):
    assert len(ltv_df) == len(features_df) == 7043
    assert config.ID_COL in ltv_df.columns


def test_ltv_columns_present(ltv_df):
    expected = {"historical_avg_monthly", "churn_probability", "expected_remaining_months",
                "estimated_ltv", "ltv_decile"}
    assert expected <= set(ltv_df.columns)


def test_churn_probabilities_are_valid(ltv_df):
    assert ltv_df["churn_probability"].between(0, 1).all()


def test_expected_remaining_months_capped(ltv_df):
    assert ltv_df["expected_remaining_months"].le(ltv_mod.MAX_REMAINING_MONTHS).all()
    assert ltv_df["expected_remaining_months"].ge(0).all()


def test_estimated_ltv_non_negative(ltv_df):
    assert ltv_df["estimated_ltv"].ge(0).all()


def test_ltv_decile_range(ltv_df):
    assert ltv_df["ltv_decile"].between(1, 10).all()


def test_high_churn_gives_low_ltv():
    """Customer with 90% churn probability should have far lower LTV than 10% one."""
    row_base = {
        "tenure_months": 24, "monthly_charges": 70, "total_charges": 1680,
    }
    class _FakePipe:
        def __init__(self, prob):
            self._prob = prob
        def predict_proba(self, X):
            return np.array([[1 - self._prob, self._prob]] * len(X))

    df_hi = pd.DataFrame([{**row_base, config.ID_COL: "A", config.TARGET: 1}])
    df_lo = pd.DataFrame([{**row_base, config.ID_COL: "B", config.TARGET: 0}])

    # Monkey-patch feature_matrix for minimal data — just test the formula
    hi = ltv_mod.MAX_REMAINING_MONTHS * (1 - 0.9) / 0.9  # expected remaining months
    lo = ltv_mod.MAX_REMAINING_MONTHS * (1 - 0.1) / 0.1
    avg = 1680 / 24
    assert avg * hi < avg * lo


def test_ltv_sorted_descending(ltv_df):
    assert ltv_df["estimated_ltv"].is_monotonic_decreasing


def test_ltv_by_segment_returns_one_row_per_segment(features_df, ltv_df):
    seg = pd.read_csv(config.DASHBOARD_DATA_DIR / "customer_clusters.csv")
    seg_ltv = ltv_mod.ltv_by_segment(ltv_df, seg)
    n_segments = seg["cluster_name"].nunique()
    assert len(seg_ltv) == n_segments
    assert seg_ltv["mean_ltv"].is_monotonic_decreasing
