"""Tests for src/winback_scoring.py."""
from __future__ import annotations
import pytest
from src import winback_scoring as wb, feature_engineering as fe, model_training as mt


@pytest.fixture(scope="module")
def pipe_and_df():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    return pipes["XGBoost"], df


def test_only_churned_customers(pipe_and_df):
    pipe, df = pipe_and_df
    scored = wb.winback_score(df, pipe)
    # All rows should be from the churned subset
    assert len(scored) == int(df[df["churn_flag"] == 1].shape[0])


def test_winback_score_range(pipe_and_df):
    pipe, df = pipe_and_df
    scored = wb.winback_score(df, pipe)
    assert scored["winback_score"].between(0, 1).all()


def test_winback_priority_range(pipe_and_df):
    pipe, df = pipe_and_df
    scored = wb.winback_score(df, pipe)
    assert scored["winback_priority"].between(1, 10).all()


def test_winback_value_positive(pipe_and_df):
    pipe, df = pipe_and_df
    scored = wb.winback_score(df, pipe)
    assert (scored["winback_value"] >= 0).all()


def test_tier_summary_rows(pipe_and_df):
    pipe, df = pipe_and_df
    scored   = wb.winback_score(df, pipe)
    tier_tbl = wb.winback_tier_summary(scored)
    assert len(tier_tbl) == 10
    assert tier_tbl["customers"].sum() == len(scored)


def test_top_decile_highest_winback_score(pipe_and_df):
    pipe, df = pipe_and_df
    scored   = wb.winback_score(df, pipe)
    tier_tbl = wb.winback_tier_summary(scored)
    assert tier_tbl.iloc[0]["avg_winback_score"] > tier_tbl.iloc[-1]["avg_winback_score"]
