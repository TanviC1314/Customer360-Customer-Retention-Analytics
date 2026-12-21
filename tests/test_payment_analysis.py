"""Tests for src/payment_analysis.py."""
from __future__ import annotations
import pytest
from src import payment_analysis as pa, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


def test_payment_churn_table_covers_all_methods(df):
    tbl = pa.payment_churn_table(df)
    expected = df["payment_method"].nunique()
    assert len(tbl) == expected


def test_churn_rates_between_0_and_100(df):
    tbl = pa.payment_churn_table(df)
    assert tbl["churn_rate_pct"].between(0, 100).all()


def test_autopay_lower_churn_than_manual(df):
    auto_tbl = pa.autopay_comparison(df)
    autopay = auto_tbl.loc[auto_tbl["payment_type"] == "Autopay", "churn_rate_pct"].values[0]
    manual  = auto_tbl.loc[auto_tbl["payment_type"] == "Manual pay", "churn_rate_pct"].values[0]
    assert autopay < manual


def test_chi_square_significant(df):
    chi2 = pa.chi_square_test(df)
    assert chi2["significant"]
    assert chi2["p_value"] < 0.001


def test_cramers_v_between_0_and_1(df):
    chi2 = pa.chi_square_test(df)
    assert 0 <= chi2["cramers_v"] <= 1


def test_autopay_comparison_two_rows(df):
    auto_tbl = pa.autopay_comparison(df)
    assert len(auto_tbl) == 2


def test_payment_customers_sum_to_total(df):
    tbl = pa.payment_churn_table(df)
    assert tbl["customers"].sum() == len(df)
