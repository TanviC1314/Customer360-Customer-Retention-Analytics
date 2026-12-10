"""Tests for src/threshold_optimization.py."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from src import threshold_optimization as to


@pytest.fixture(scope="module")
def mock_pipe():
    """A simple fixed-probability classifier for testing."""
    class FixedProbClassifier:
        def predict_proba(self, X):
            n = len(X)
            probs = np.linspace(0.1, 0.9, n)
            return np.column_stack([1 - probs, probs])
    return FixedProbClassifier()


@pytest.fixture(scope="module")
def synth_data():
    rng = np.random.default_rng(42)
    n = 300
    X = pd.DataFrame({"a": rng.standard_normal(n)})
    y = pd.Series(rng.integers(0, 2, n), name="churn_flag")
    return X, y


def test_threshold_metrics_table_shape(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y, thresholds=np.linspace(0.1, 0.9, 9))
    assert len(tbl) == 9
    for col in ["threshold", "precision", "recall", "f1", "fbeta", "cost_per_customer"]:
        assert col in tbl.columns


def test_metrics_between_0_and_1(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y, thresholds=np.array([0.3, 0.5, 0.7]))
    assert tbl["precision"].between(0, 1).all()
    assert tbl["recall"].between(0, 1).all()


def test_find_optimal_thresholds_returns_dict(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y)
    opt = to.find_optimal_thresholds(tbl)
    for key in ["fbeta_threshold", "cost_threshold", "fbeta_value", "cost_per_customer"]:
        assert key in opt


def test_optimal_threshold_beats_default_fbeta(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y)
    opt = to.find_optimal_thresholds(tbl)
    assert opt["fbeta_value"] >= opt["default_fbeta"] - 1e-6


def test_optimal_cost_beats_default_cost(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y)
    opt = to.find_optimal_thresholds(tbl)
    assert opt["cost_per_customer"] <= opt["default_cost"] + 1e-6


def test_high_threshold_favours_precision(mock_pipe, synth_data):
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y, thresholds=np.array([0.2, 0.8]))
    assert tbl.loc[tbl["threshold"] == 0.8, "precision"].values[0] >= \
           tbl.loc[tbl["threshold"] == 0.2, "precision"].values[0] - 0.1


def test_report_written(tmp_path, mock_pipe, synth_data, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    (tmp_path / "tables").mkdir(parents=True)
    (tmp_path / "figures").mkdir(parents=True)
    X, y = synth_data
    tbl = to.threshold_metrics_table(mock_pipe, X, y)
    opt = to.find_optimal_thresholds(tbl)
    to.write_report(opt)
    assert (tmp_path / "threshold_optimization_results.md").exists()
