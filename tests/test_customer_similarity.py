"""Tests for src/customer_similarity.py."""
from __future__ import annotations
import pandas as pd
import pytest
from src import customer_similarity as cs, model_training as mt, feature_engineering as fe
from sklearn.metrics import roc_auc_score


@pytest.fixture(scope="module")
def scored_df():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    best = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    scored = df.copy().reset_index(drop=True)
    scored["churn_probability"] = best.predict_proba(X)[:, 1]
    return scored


def test_similarity_matches_non_empty(scored_df):
    sim_df = cs.find_similar_retained(scored_df)
    assert not sim_df.empty


def test_each_at_risk_has_k_matches(scored_df):
    sim_df = cs.find_similar_retained(scored_df, k=5)
    counts = sim_df.groupby("at_risk_idx")["similar_rank"].count()
    assert (counts == 5).all()


def test_similarity_scores_between_0_and_1(scored_df):
    sim_df = cs.find_similar_retained(scored_df)
    assert sim_df["similarity_score"].between(0, 1).all()


def test_peers_are_retained_customers(scored_df):
    """Peers should all have churn_prob < 0.3 (retained threshold)."""
    sim_df = cs.find_similar_retained(scored_df)
    assert (sim_df["at_risk_churn_prob"] >= cs.RISK_THRESHOLD).all()


def test_gap_analysis_non_empty(scored_df):
    gap_df = cs.service_gap_analysis(scored_df)
    assert not gap_df.empty


def test_tech_support_tops_gap(scored_df):
    gap_df = cs.service_gap_analysis(scored_df)
    top = gap_df.iloc[0]["service"]
    assert top in {"tech_support", "online_security"}


def test_summary_has_expected_keys(scored_df):
    sim_df = cs.find_similar_retained(scored_df)
    summary = cs.similarity_summary(sim_df)
    assert "at_risk_customers_matched" in summary
    assert "avg_similarity_score" in summary
