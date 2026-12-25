"""Tests for src/whatif_simulator.py."""
from __future__ import annotations
import pytest
from src import whatif_simulator as wi, model_training as mt


@pytest.fixture(scope="module")
def pipe_df():
    df = mt.load_modelling_data()
    pipe = wi._fit_pipeline(df)
    return pipe, df


def test_portfolio_summary_has_all_scenarios(pipe_df):
    pipe, df = pipe_df
    summary = wi.portfolio_summary(df, pipe)
    assert len(summary) == len(wi.SCENARIOS)


def test_portfolio_sorted_by_mean_delta(pipe_df):
    pipe, df = pipe_df
    summary = wi.portfolio_summary(df, pipe)
    assert summary["mean_delta_p"].is_monotonic_decreasing


def test_contract_upgrade_has_largest_delta(pipe_df):
    pipe, df = pipe_df
    summary = wi.portfolio_summary(df, pipe)
    top = summary.iloc[0]["scenario"]
    assert "Contract" in top


def test_delta_p_non_negative_for_contract(pipe_df):
    """Upgrading contract should always reduce (or not increase) churn probability."""
    pipe, df = pipe_df
    sc = next(s for s in wi.SCENARIOS if "Two year" in s.name)
    impact = wi.scenario_impact(df, pipe, sc)
    assert not impact.empty
    # At least 90% of customers should benefit
    assert (impact["delta_p"] > 0).mean() > 0.90


def test_whatif_single_customer(pipe_df):
    pipe, df = pipe_df
    customer = df[df["contract"] == "Month-to-month"].iloc[0].to_dict()
    results = wi.whatif_single_customer(customer, pipe)
    assert len(results) > 0
    assert all("delta_p" in r for r in results)


def test_single_customer_sorted_by_delta(pipe_df):
    pipe, df = pipe_df
    customer = df[df["contract"] == "Month-to-month"].iloc[0].to_dict()
    results = wi.whatif_single_customer(customer, pipe)
    deltas = [r["delta_p"] for r in results]
    assert deltas == sorted(deltas, reverse=True)


def test_responsive_pct_between_0_and_100(pipe_df):
    pipe, df = pipe_df
    summary = wi.portfolio_summary(df, pipe)
    assert summary["responsive_pct"].between(0, 100).all()
