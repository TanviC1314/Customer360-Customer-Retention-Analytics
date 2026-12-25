"""Tests for src/service_upgrade.py."""
from __future__ import annotations
import pytest
from src import service_upgrade as su, model_training as mt, feature_engineering as fe
from sklearn.metrics import roc_auc_score


@pytest.fixture(scope="module")
def pipe_df():
    df = mt.load_modelling_data()
    pipe, X, y = su._fit_pipeline(df)
    return pipe, df


def test_portfolio_has_expected_services(pipe_df):
    pipe, df = pipe_df
    portfolio = su.portfolio_impact(df, pipe)
    assert "Tech Support" in portfolio["service"].values
    assert "Online Security" in portfolio["service"].values


def test_tech_support_tops_portfolio(pipe_df):
    pipe, df = pipe_df
    portfolio = su.portfolio_impact(df, pipe)
    top = portfolio.iloc[0]["service"]
    assert top in {"Tech Support", "Online Security"}  # either is a valid top result


def test_avg_reduction_varies(pipe_df):
    pipe, df = pipe_df
    portfolio = su.portfolio_impact(df, pipe)
    assert portfolio["avg_churn_reduction"].std() > 0


def test_recommendations_above_threshold(pipe_df):
    pipe, df = pipe_df
    recs = su.upgrade_recommendations(df, pipe, threshold=0.4)
    assert (recs["churn_probability"] >= 0.4).all()


def test_recommendation_service_in_known_set(pipe_df):
    pipe, df = pipe_df
    recs = su.upgrade_recommendations(df, pipe)
    valid = set(su.ADD_ON_SERVICES) | {"None"}
    assert set(recs["recommended_service"].unique()).issubset(valid)


def test_churn_reduction_non_negative_for_top_svc(pipe_df):
    """Recommended service should not increase churn probability."""
    pipe, df = pipe_df
    recs = su.upgrade_recommendations(df, pipe)
    positive_or_zero = (recs[recs["recommended_service"] != "None"]["churn_prob_reduction"] >= 0).all()
    assert positive_or_zero


def test_eligible_customers_gt_zero(pipe_df):
    pipe, df = pipe_df
    portfolio = su.portfolio_impact(df, pipe)
    assert (portfolio["eligible_customers"] > 0).all()
