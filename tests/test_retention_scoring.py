"""Tests for src/retention_scoring.py (retention campaign scoring, Phase 2 enhancement 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, feature_engineering as fe, model_training as mt
from src import retention_scoring as rs


@pytest.fixture(scope="module")
def fitted_pipe(features_df):
    X, y = fe.get_feature_matrix(features_df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    return models["XGBoost"].fit(X_train, y_train)


@pytest.fixture(scope="module")
def scored(features_df, fitted_pipe):
    return rs.score_customers(features_df, fitted_pipe)


def test_scored_covers_all_customers(scored, features_df):
    assert len(scored) == len(features_df) == 7043
    assert config.ID_COL in scored.columns


def test_required_columns_present(scored):
    for col in ("churn_probability", "active_mrr", "retention_score", "priority_decile", "recommended_action"):
        assert col in scored.columns


def test_churned_customers_have_zero_active_mrr(scored):
    churned = scored[scored[config.TARGET] == 1]
    assert churned["active_mrr"].eq(0).all()
    assert churned["retention_score"].eq(0).all()


def test_active_customers_have_positive_active_mrr(scored, features_df):
    n_active = (features_df[config.TARGET] == 0).sum()
    assert scored.loc[scored[config.TARGET] == 0, "active_mrr"].gt(0).sum() == n_active


def test_retention_score_equals_product(scored):
    # Both sides are independently rounded to 4dp; allow for accumulated rounding
    expected = scored["churn_probability"] * scored["active_mrr"]
    assert np.allclose(scored["retention_score"], expected, atol=0.01)


def test_sorted_descending_by_retention_score(scored):
    assert scored["retention_score"].is_monotonic_decreasing


def test_priority_decile_range(scored):
    assert scored["priority_decile"].between(1, 10).all()


def test_decile_summary_has_ten_rows(scored):
    summary = rs.decile_summary(scored)
    assert len(summary) == 10
    assert "total_mrr_at_risk" in summary.columns
    assert summary["total_mrr_at_risk"].ge(0).all()


def test_action_map_covers_all_deciles():
    for d in range(1, 11):
        action = rs._decile_to_action(d)
        assert action and len(action) > 0


def test_report_written(scored, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    (tmp_path / "tables").mkdir(parents=True, exist_ok=True)
    summary = rs.decile_summary(scored)
    total = scored.loc[scored[config.TARGET] == 0, "retention_score"].sum()
    rs.write_report(summary, float(total), scored.head(5))
    assert (tmp_path / "retention_scoring_results.md").exists()
