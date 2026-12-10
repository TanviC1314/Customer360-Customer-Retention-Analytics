"""Tests for src/lift_analysis.py."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from src import lift_analysis as la


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(0)
    n = 1000
    probs = rng.uniform(0, 1, n)
    y = pd.Series((probs + rng.uniform(-0.3, 0.3, n)).clip(0, 1) > 0.5, dtype=int)
    return probs, y


def test_lift_table_has_10_deciles(synth):
    probs, y = synth
    tbl = la.decile_lift_table(probs, y)
    assert len(tbl) == 10


def test_lift_monotonically_decreasing(synth):
    probs, y = synth
    tbl = la.decile_lift_table(probs, y)
    assert tbl["lift"].is_monotonic_decreasing


def test_cum_gain_ends_at_100(synth):
    probs, y = synth
    tbl = la.decile_lift_table(probs, y)
    assert abs(tbl["cum_gain_pct"].iloc[-1] - 100.0) < 0.5


def test_ks_between_0_and_1(synth):
    probs, y = synth
    ks = la.ks_statistic(probs, y)
    assert 0 <= ks <= 1


def test_gini_between_0_and_1(synth):
    probs, y = synth
    gini = la.gini_coefficient(probs, y)
    assert 0 <= gini <= 1


def test_customers_sum_to_total(synth):
    probs, y = synth
    tbl = la.decile_lift_table(probs, y)
    assert tbl["customers"].sum() == len(y)


def test_top_decile_lift_above_1(synth):
    probs, y = synth
    tbl = la.decile_lift_table(probs, y)
    assert tbl.loc[tbl["decile"] == 1, "lift"].values[0] > 1.0
