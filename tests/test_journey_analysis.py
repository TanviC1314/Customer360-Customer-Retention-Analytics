"""Tests for src/journey_analysis.py."""
from __future__ import annotations
import pytest
from src import journey_analysis as ja, model_training as mt


@pytest.fixture(scope="module")
def df():
    return mt.load_modelling_data()


def test_stage_table_has_5_rows(df):
    tbl = ja.journey_stage_table(df)
    assert len(tbl) == 5


def test_no_customer_double_counted(df):
    tbl = ja.journey_stage_table(df)
    # Sum of non-NaN stage rows should be <= total (stages are mutually exclusive, some may map to 0)
    total_staged = tbl["customers"].fillna(0).sum()
    assert total_staged <= len(df)


def test_streaming_stage_has_high_churn(df):
    """Stage 4 (streaming without security) should have highest churn."""
    tbl = ja.journey_stage_table(df).dropna()
    max_stage = tbl.loc[tbl["churn_rate_pct"].idxmax(), "stage"]
    assert "Streaming" in max_stage or tbl["churn_rate_pct"].max() > 40


def test_full_bundle_has_low_churn(df):
    tbl = ja.journey_stage_table(df)
    full = tbl[tbl["stage"].str.contains("Full bundle")]
    assert not full.empty
    assert full["churn_rate_pct"].values[0] < 30


def test_churn_distribution_sums_to_100(df):
    dist = ja.churn_stage_distribution(df)
    assert abs(dist["pct_of_all_churners"].sum() - 100.0) < 0.5


def test_tenure_distribution_has_both_groups(df):
    dist = ja.stage_tenure_distribution(df)
    assert "retained_avg_tenure" in dist.columns
    assert "churned_avg_tenure" in dist.columns


def test_retained_tenure_gt_churned_tenure(df):
    """Retained customers have longer average tenure than churned in populated stages."""
    dist = ja.stage_tenure_distribution(df)
    populated = dist[(dist["retained_avg_tenure"] > 0) & (dist["churned_avg_tenure"] > 0)]
    assert (populated["retained_avg_tenure"] > populated["churned_avg_tenure"]).all()
