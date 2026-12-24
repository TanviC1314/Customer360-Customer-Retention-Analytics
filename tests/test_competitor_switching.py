"""Tests for src/competitor_switching.py."""
from __future__ import annotations
import pytest
from src import competitor_switching as cs, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


@pytest.fixture(scope="module")
def scored(df):
    return cs.score_customers(df)


def test_score_columns_present(scored):
    assert "switcher_score" in scored.columns
    assert "dissatisfied_score" in scored.columns
    assert "price_score" in scored.columns
    assert "churn_reason_segment" in scored.columns


def test_scores_between_0_and_1(scored):
    assert scored["switcher_score"].between(0, 1).all()
    assert scored["dissatisfied_score"].between(0, 1).all()
    assert scored["price_score"].between(0, 1).all()


def test_switcher_is_largest_segment(df):
    scored = cs.score_customers(df)
    tbl = cs.churner_segment_summary(scored)
    top_segment = tbl.iloc[0]["segment"]
    assert top_segment == "Switcher"


def test_churner_percentages_sum_to_100(df):
    scored = cs.score_customers(df)
    tbl = cs.churner_segment_summary(scored)
    assert abs(tbl["pct"].sum() - 100.0) < 0.5


def test_no_customer_unclassified_except_undetermined(scored):
    valid_segments = {"Switcher", "Dissatisfied", "Price-sensitive", "Undetermined"}
    assert set(scored["churn_reason_segment"].unique()).issubset(valid_segments)


def test_all_customers_scored(df, scored):
    assert len(scored) == len(df)
