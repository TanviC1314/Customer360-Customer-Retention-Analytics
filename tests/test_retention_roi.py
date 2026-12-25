"""Tests for src/retention_roi.py."""
from __future__ import annotations
import pytest
from src import retention_roi as rr, model_training as mt


@pytest.fixture(scope="module")
def roi_df():
    df = mt.load_modelling_data()
    scored = rr._get_scored(df)
    return rr.compute_roi(scored)


def test_roi_df_only_active_customers(roi_df):
    from src import config
    assert (roi_df[config.TARGET] == 0).all()


def test_expected_annual_loss_non_negative(roi_df):
    assert (roi_df["expected_annual_loss"] >= 0).all()


def test_intervention_assigned(roi_df):
    valid = {"Email outreach", "Account mgr call", "Loyalty discount", "None"}
    assert set(roi_df["best_intervention"].unique()).issubset(valid)


def test_tier_aggregate_non_empty(roi_df):
    tier_tbl = rr.tier_aggregate(roi_df)
    assert len(tier_tbl) > 0


def test_total_net_value_positive(roi_df):
    assert roi_df["expected_net_value"].sum() > 0


def test_break_even_probs_between_0_and_1():
    be = rr.break_even_probabilities()
    for col in [t.name for t in rr.TIERS]:
        if col in be.columns:
            assert be[col].between(0, 1).all()


def test_roi_sorted_by_annual_loss(roi_df):
    assert roi_df["expected_annual_loss"].is_monotonic_decreasing
