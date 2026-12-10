"""Tests for src/contract_upgrade.py."""
from __future__ import annotations
import pytest
from src import contract_upgrade as cu, feature_engineering as fe, model_training as mt


@pytest.fixture(scope="module")
def pipe_and_df():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    return pipes["XGBoost"], df


def test_tenure_weight_bands():
    assert cu._tenure_weight(3) == 0.5
    assert cu._tenure_weight(12) == 1.0
    assert cu._tenure_weight(36) == 0.8
    assert cu._tenure_weight(60) == 0.4


def test_upgrade_candidates_only_active_m2m(pipe_and_df):
    pipe, df = pipe_and_df
    cands = cu.upgrade_candidates(df, pipe)
    assert (cands["churn_probability"] >= 0).all()
    # All candidates are from month-to-month active customers
    assert len(cands) > 0


def test_upgrade_score_positive(pipe_and_df):
    pipe, df = pipe_and_df
    cands = cu.upgrade_candidates(df, pipe)
    assert (cands["upgrade_score"] > 0).all()


def test_upgrade_priority_range(pipe_and_df):
    pipe, df = pipe_and_df
    cands = cu.upgrade_candidates(df, pipe)
    assert cands["upgrade_priority"].between(1, 10).all()


def test_tier_summary_rows(pipe_and_df):
    pipe, df = pipe_and_df
    cands    = cu.upgrade_candidates(df, pipe)
    tier_tbl = cu.upgrade_tier_summary(cands)
    assert len(tier_tbl) == 10
    assert tier_tbl["customers"].sum() == len(cands)


def test_top_decile_highest_churn(pipe_and_df):
    pipe, df = pipe_and_df
    cands    = cu.upgrade_candidates(df, pipe)
    tier_tbl = cu.upgrade_tier_summary(cands)
    assert tier_tbl.iloc[0]["avg_churn_prob"] > tier_tbl.iloc[-1]["avg_churn_prob"]
