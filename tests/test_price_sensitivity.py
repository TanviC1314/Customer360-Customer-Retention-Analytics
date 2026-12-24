"""Tests for src/price_sensitivity.py."""
from __future__ import annotations
import pytest
from src import price_sensitivity as ps, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


def test_charge_decile_table_has_10_rows(df):
    tbl = ps.charge_decile_table(df)
    assert len(tbl) == 10


def test_charge_band_table_has_4_rows(df):
    tbl = ps.charge_band_table(df)
    assert len(tbl) == 4


def test_charge_band_customers_sum_to_total(df):
    tbl = ps.charge_band_table(df)
    assert tbl["customers"].sum() == len(df)


def test_point_biserial_positive(df):
    pb = ps.point_biserial(df)
    assert pb["r"] > 0
    assert pb["significant"]


def test_elasticity_is_positive(df):
    decile = ps.charge_decile_table(df)
    e = ps.price_elasticity(decile)
    assert e > 0  # higher charges → higher churn in this dataset


def test_churn_rates_between_0_and_100(df):
    tbl = ps.charge_decile_table(df)
    assert tbl["churn_rate_pct"].between(0, 100).all()


def test_premium_band_has_high_churn(df):
    tbl = ps.charge_band_table(df)
    low_rate     = tbl.loc[tbl["band"] == "Low (<$40)", "churn_rate_pct"].values[0]
    premium_rate = tbl.loc[tbl["band"] == "Premium (>$85)", "churn_rate_pct"].values[0]
    assert premium_rate > low_rate
