"""Tests for src/churn_seasonality.py."""
from __future__ import annotations
import pytest
from src import churn_seasonality as cs, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


def test_tenure_table_covers_full_range(df):
    tbl = cs.tenure_churn_table(df)
    assert tbl["tenure_month"].min() >= 1
    assert tbl["tenure_month"].max() <= 72


def test_quarter_band_table_non_empty(df):
    tbl = cs.quarter_band_table(df)
    assert len(tbl) > 0


def test_first_year_has_12_rows(df):
    tbl = cs.first_year_breakdown(df)
    assert len(tbl) == 12


def test_early_quarters_have_high_churn(df):
    """Q1 (mo 1-3) should be a critical window."""
    tbl = cs.quarter_band_table(df)
    q1 = tbl[tbl["quarter_band"].str.startswith("Q1")]
    assert not q1.empty
    assert q1["churn_rate_pct"].values[0] > 35


def test_critical_windows_identified(df):
    tbl = cs.quarter_band_table(df)
    windows = cs.critical_windows(tbl, threshold=35.0)
    assert len(windows) > 0


def test_late_tenure_low_churn(df):
    """Customers at 61+ months should have much lower churn than early months."""
    tbl = cs.tenure_churn_table(df)
    early = tbl[tbl["tenure_month"] <= 6]["churn_rate_pct"].mean()
    late  = tbl[tbl["tenure_month"] >= 61]["churn_rate_pct"].mean()
    assert early > late


def test_survival_by_contract_has_all_contracts(df):
    survival = cs.survival_by_contract(df)
    expected_contracts = df["contract"].unique()
    for c in expected_contracts:
        assert c in survival["contract"].values
