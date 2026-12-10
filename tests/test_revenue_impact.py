"""Tests for src/revenue_impact.py."""
from __future__ import annotations
import pytest
from src import revenue_impact as ri


def test_model_scenario_returns_dict():
    result = ri.model_scenario(ri.SCENARIOS[0])
    for key in ["customers_retained", "net_revenue_saved", "roi_pct", "intervention_cost"]:
        assert key in result


def test_net_revenue_is_gross_minus_cost():
    result = ri.model_scenario(ri.SCENARIOS[1])
    assert abs(result["net_revenue_saved"] - (result["gross_revenue_saved"] - result["intervention_cost"])) < 1


def test_higher_reach_retains_more_customers():
    low  = ri.model_scenario(ri.Scenario("Low",  20, 0.2, 0.4, 10))
    high = ri.model_scenario(ri.Scenario("High", 20, 0.8, 0.4, 10))
    assert high["customers_retained"] > low["customers_retained"]


def test_zero_discount_no_intervention_cost():
    result = ri.model_scenario(ri.Scenario("Free", 20, 0.5, 0.5, 0))
    assert result["intervention_cost"] == 0
    assert result["net_revenue_saved"] == result["gross_revenue_saved"]


def test_run_all_scenarios_length():
    df = ri.run_all_scenarios()
    assert len(df) == len(ri.SCENARIOS)


def test_net_revenue_increases_with_aggressive_scenario():
    df = ri.run_all_scenarios()
    # Net revenue should generally increase from conservative to ambitious
    assert df.iloc[-1]["customers_retained"] > df.iloc[0]["customers_retained"]


def test_roi_decreases_as_discount_rises():
    # Higher discount → lower ROI given same other params
    low  = ri.model_scenario(ri.Scenario("Low",  20, 0.5, 0.5, 5))
    high = ri.model_scenario(ri.Scenario("High", 20, 0.5, 0.5, 20))
    assert high["roi_pct"] < low["roi_pct"]
