"""Tests for src/demographic_analysis.py."""
from __future__ import annotations
import pytest
from src import demographic_analysis as da, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


def test_summary_covers_expected_columns(df):
    summary = da.demographic_summary(df)
    assert "senior_citizen" in summary
    assert "gender" in summary


def test_churn_rates_between_0_and_100(df):
    summary = da.demographic_summary(df)
    for tbl in summary.values():
        assert tbl["churn_rate_pct"].between(0, 100).all()


def test_gender_not_significant(df):
    chi_tbl = da.chi_square_results(df)
    gender_row = chi_tbl[chi_tbl["feature"] == "Gender (Male vs Female)"]
    assert not gender_row.empty
    assert not gender_row.iloc[0]["significant"]


def test_senior_citizen_significant(df):
    chi_tbl = da.chi_square_results(df)
    row = chi_tbl[chi_tbl["feature"] == "Senior citizen"]
    assert row.iloc[0]["significant"]


def test_cramers_v_between_0_and_1(df):
    chi_tbl = da.chi_square_results(df)
    assert chi_tbl["cramers_v"].between(0, 1).all()


def test_intersectional_table_sorted(df):
    intersect = da.intersectional_table(df)
    assert not intersect.empty
    assert intersect["churn_rate_pct"].is_monotonic_decreasing


def test_customer_counts_in_summary(df):
    summary = da.demographic_summary(df)
    for col, tbl in summary.items():
        assert tbl["customers"].sum() == len(df)
