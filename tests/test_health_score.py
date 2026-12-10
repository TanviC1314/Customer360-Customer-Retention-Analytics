"""Tests for src/health_score.py."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from src import health_score as hs, feature_engineering as fe, model_training as mt


@pytest.fixture(scope="module")
def pipe_and_df():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    pipe = pipes["XGBoost"]
    return pipe, df


def test_health_score_range(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    assert health_df["health_score"].between(0, 100).all()


def test_health_score_covers_all_customers(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    assert len(health_df) == len(df)


def test_health_tier_values(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    assert set(health_df["health_tier"].dropna()) == {"Critical", "At-risk", "Healthy"}


def test_critical_has_highest_churn(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    tier_tbl  = hs.health_tier_summary(health_df)
    crit = tier_tbl.loc[tier_tbl["tier"] == "Critical", "avg_churn_prob"].values[0]
    healthy = tier_tbl.loc[tier_tbl["tier"] == "Healthy", "avg_churn_prob"].values[0]
    assert crit > healthy


def test_weights_sum_to_one():
    assert abs(sum(hs.WEIGHTS.values()) - 1.0) < 1e-9


def test_health_score_negatively_correlated_with_churn(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    corr = health_df[["health_score", "churn_probability"]].corr().iloc[0, 1]
    assert corr < -0.5


def test_tier_summary_customer_count(pipe_and_df):
    pipe, df = pipe_and_df
    health_df = hs.compute_health_scores(df, pipe)
    tier_tbl  = hs.health_tier_summary(health_df)
    assert tier_tbl["customers"].sum() == len(df)
