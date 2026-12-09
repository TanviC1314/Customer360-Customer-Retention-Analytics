"""Tests for src/feature_importance.py (multi-method importance, Phase 2 enhancement 3)."""

from __future__ import annotations

import pandas as pd
import pytest

from src import config, feature_engineering as fe, model_training as mt
from src import feature_importance as fi
from src.explainability import compute_shap_values, global_importance, aggregate_to_original, _get_preprocessor_and_model, _encoded_feature_names, _ohe_to_original_mapping


@pytest.fixture(scope="module")
def fitted_xgb_and_data(features_df):
    X, y = fe.get_feature_matrix(features_df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipe = models["XGBoost"].fit(X_train, y_train)
    return pipe, X_train, X_test, y_train, y_test


def test_permutation_importance_covers_all_original_features(fitted_xgb_and_data, features_df):
    pipe, _, X_test, _, y_test = fitted_xgb_and_data
    perm = fi.permutation_importance_df(pipe, X_test, y_test, n_repeats=3)
    # Every column of X_test should appear
    assert set(perm["feature"]) == set(X_test.columns)
    assert "permutation_importance" in perm.columns
    assert perm["permutation_importance"].dtype == float


def test_permutation_importance_sorted_descending(fitted_xgb_and_data):
    pipe, _, X_test, _, y_test = fitted_xgb_and_data
    perm = fi.permutation_importance_df(pipe, X_test, y_test, n_repeats=3)
    assert perm["permutation_importance"].is_monotonic_decreasing


def test_lr_odds_ratios_covers_model_features(fitted_xgb_and_data):
    _, X_train, _, y_train, _ = fitted_xgb_and_data
    lr = fi.lr_odds_ratios(None, X_train, y_train)
    assert "feature" in lr.columns and "lr_abs_log_odds" in lr.columns
    assert lr["lr_abs_log_odds"].ge(0).all()
    assert len(lr) > 0


def test_lr_odds_ratios_sorted_descending(fitted_xgb_and_data):
    _, X_train, _, y_train, _ = fitted_xgb_and_data
    lr = fi.lr_odds_ratios(None, X_train, y_train)
    assert lr["lr_abs_log_odds"].is_monotonic_decreasing


def test_combined_table_has_avg_rank(fitted_xgb_and_data, features_df):
    pipe, X_train, X_test, y_train, y_test = fitted_xgb_and_data
    perm = fi.permutation_importance_df(pipe, X_test, y_test, n_repeats=3)
    shap_vals, _, enc_names = compute_shap_values(pipe, fe.get_feature_matrix(features_df)[0], sample_size=300)
    preprocessor, _ = _get_preprocessor_and_model(pipe)
    mapping = _ohe_to_original_mapping(preprocessor, enc_names)
    shap_agg = aggregate_to_original(shap_vals, enc_names, mapping)
    shap_imp = global_importance(shap_agg)
    lr = fi.lr_odds_ratios(None, X_train, y_train)
    combined = fi.combined_table(perm, shap_imp, lr)
    assert "avg_rank" in combined.columns
    assert combined["avg_rank"].is_monotonic_increasing
    assert len(combined) > 0


def test_contract_in_top_3_across_methods(fitted_xgb_and_data, features_df):
    """Contract type must rank top-3 by average rank (domain and SHAP agree)."""
    pipe, X_train, X_test, y_train, y_test = fitted_xgb_and_data
    perm = fi.permutation_importance_df(pipe, X_test, y_test, n_repeats=3)
    shap_vals, _, enc_names = compute_shap_values(pipe, fe.get_feature_matrix(features_df)[0], sample_size=300)
    preprocessor, _ = _get_preprocessor_and_model(pipe)
    mapping = _ohe_to_original_mapping(preprocessor, enc_names)
    shap_agg = aggregate_to_original(shap_vals, enc_names, mapping)
    shap_imp = global_importance(shap_agg)
    lr = fi.lr_odds_ratios(None, X_train, y_train)
    combined = fi.combined_table(perm, shap_imp, lr)
    assert "contract" in combined["feature"].iloc[:3].values


def test_report_written(fitted_xgb_and_data, features_df, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    (tmp_path / "tables").mkdir(parents=True, exist_ok=True)
    pipe, X_train, X_test, y_train, y_test = fitted_xgb_and_data
    perm = fi.permutation_importance_df(pipe, X_test, y_test, n_repeats=2)
    shap_vals, _, enc_names = compute_shap_values(pipe, fe.get_feature_matrix(features_df)[0], sample_size=200)
    preprocessor, _ = _get_preprocessor_and_model(pipe)
    mapping = _ohe_to_original_mapping(preprocessor, enc_names)
    shap_agg = aggregate_to_original(shap_vals, enc_names, mapping)
    shap_imp = global_importance(shap_agg)
    lr = fi.lr_odds_ratios(None, X_train, y_train)
    combined = fi.combined_table(perm, shap_imp, lr)
    fi.write_report(combined)
    assert (tmp_path / "feature_importance_results.md").exists()
