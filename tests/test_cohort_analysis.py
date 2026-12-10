"""Tests for src/cohort_analysis.py."""
from __future__ import annotations
import pytest
from src import config
from src import cohort_analysis as ca


def test_assign_cohort_boundaries(features_df):
    cohorts = ca.assign_cohort(features_df["tenure_months"])
    assert set(cohorts.dropna()).issubset(set(ca.COHORT_LABELS))


def test_tenure_cohort_table_covers_all_customers(features_df):
    tbl = ca.tenure_cohort_table(features_df)
    assert tbl["customers"].sum() == len(features_df)
    assert len(tbl) == len(ca.COHORT_LABELS)


def test_new_customers_have_highest_churn(features_df):
    tbl = ca.tenure_cohort_table(features_df)
    assert tbl.iloc[0]["churn_rate_pct"] > tbl.iloc[-1]["churn_rate_pct"]


def test_long_tenured_customers_have_lowest_churn(features_df):
    tbl = ca.tenure_cohort_table(features_df)
    assert tbl.iloc[-1]["churn_rate_pct"] == tbl["churn_rate_pct"].min()


def test_contract_cohort_table_has_three_contract_types(features_df):
    tbl = ca.contract_cohort_table(features_df)
    assert set(tbl["contract"]) == {"Month-to-month", "One year", "Two year"}


def test_churn_rates_between_0_and_100(features_df):
    tbl = ca.tenure_cohort_table(features_df)
    assert tbl["churn_rate_pct"].between(0, 100).all()


def test_report_written(features_df, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    (tmp_path / "tables").mkdir(parents=True, exist_ok=True)
    tbl = ca.tenure_cohort_table(features_df)
    ctbl = ca.contract_cohort_table(features_df)
    ca.write_report(tbl, ctbl)
    assert (tmp_path / "cohort_analysis_results.md").exists()
