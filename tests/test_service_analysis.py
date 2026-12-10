"""Tests for src/service_analysis.py."""
from __future__ import annotations
import pytest
from src import service_analysis as sa


def test_addon_churn_table_covers_all_services(features_df):
    tbl = sa.addon_churn_table(features_df)
    present = [c for c in sa.ADDON_SERVICES if c in features_df.columns]
    assert set(tbl["service"]) == set(present)


def test_addon_churn_table_has_two_rows_per_service(features_df):
    tbl = sa.addon_churn_table(features_df)
    assert tbl.groupby("service").size().eq(2).all()


def test_service_reduces_churn(features_df):
    tbl = sa.addon_churn_table(features_df)
    for svc in ["online_security", "tech_support"]:
        if svc not in features_df.columns:
            continue
        with_svc    = tbl.loc[(tbl["service"] == svc) & tbl["has_service"], "churn_rate_pct"].values[0]
        without_svc = tbl.loc[(tbl["service"] == svc) & ~tbl["has_service"], "churn_rate_pct"].values[0]
        assert without_svc > with_svc


def test_bundle_size_table_covers_0_to_6(features_df):
    tbl = sa.bundle_size_table(features_df)
    present = [c for c in sa.ADDON_SERVICES if c in features_df.columns]
    assert len(tbl) == len(present) + 1


def test_bundle_size_customers_sum_to_total(features_df):
    tbl = sa.bundle_size_table(features_df)
    assert tbl["customers"].sum() == len(features_df)


def test_full_bundle_has_lowest_churn(features_df):
    # Customers with all 6 add-ons churn the least
    tbl = sa.bundle_size_table(features_df).dropna(subset=["churn_rate_pct"])
    present = [c for c in sa.ADDON_SERVICES if c in features_df.columns]
    max_bundle = len(present)
    assert tbl.loc[tbl["bundle_size"] == max_bundle, "churn_rate_pct"].values[0] == tbl["churn_rate_pct"].min()


def test_pairwise_churn_table_returns_sorted_rows(features_df):
    tbl = sa.pairwise_churn_table(features_df)
    assert tbl["churn_rate_pct"].is_monotonic_increasing
