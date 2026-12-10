"""Tests for src/early_warning.py."""
from __future__ import annotations
import pytest
from src import early_warning as ew, feature_engineering as fe, model_training as mt


@pytest.fixture(scope="module")
def pipe_and_df():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    return pipes["XGBoost"], df


def test_flag_only_new_m2m(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    assert (flagged["tenure_months"] <= ew.NEW_CUSTOMER_TENURE).all()


def test_churn_prob_in_range(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    assert flagged["churn_probability"].between(0, 1).all()


def test_flagged_above_threshold(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    flagged_rows = flagged[flagged["early_warning"]]
    assert (flagged_rows["churn_probability"] >= ew.WARNING_THRESHOLD).all()


def test_summary_keys(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    summary = ew.warning_summary(flagged)
    for k in ["flagged", "safe", "flag_rate_pct", "total_new_m2m_customers"]:
        assert k in summary


def test_flagged_plus_safe_equals_total(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    summary = ew.warning_summary(flagged)
    assert summary["flagged"] + summary["safe"] == summary["total_new_m2m_customers"]


def test_flagged_higher_churn_than_safe(pipe_and_df):
    pipe, df = pipe_and_df
    flagged = ew.flag_new_customers(df, pipe)
    summary = ew.warning_summary(flagged)
    assert summary["avg_churn_prob_flagged"] > summary["avg_churn_prob_safe"]
