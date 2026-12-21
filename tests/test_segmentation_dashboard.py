"""Tests for src/segmentation_dashboard.py."""
from __future__ import annotations
import pytest
from src import segmentation_dashboard as sd


@pytest.fixture(scope="module")
def profiles():
    return sd._load_profiles()


def test_load_profiles_has_required_columns(profiles):
    for col in ["cluster_name", "customers", "churn_rate_pct", "avg_monthly_charges", "active_mrr"]:
        assert col in profiles.columns


def test_build_chart_data_labels_match_profiles(profiles):
    data = sd.build_chart_data(profiles)
    assert data["labels"] == profiles["cluster_name"].tolist()


def test_build_chart_data_lengths_consistent(profiles):
    data = sd.build_chart_data(profiles)
    n = len(profiles)
    for key in ["churn_rate", "avg_mrr", "customers", "active_mrr"]:
        assert len(data[key]) == n


def test_normalise_output_between_0_and_1(profiles):
    vals = profiles["churn_rate_pct"]
    normed = sd._normalise(vals)
    assert all(0.0 <= v <= 1.0 for v in normed)


def test_render_html_contains_chartjs(profiles):
    data = sd.build_chart_data(profiles)
    html = sd.render_html(data)
    assert "chart.js" in html.lower()


def test_render_html_contains_all_segment_names(profiles):
    data = sd.build_chart_data(profiles)
    html = sd.render_html(data)
    for name in profiles["cluster_name"]:
        # names appear in the JSON data block
        assert name[:15] in html  # first 15 chars enough to identify


def test_html_file_written(tmp_path):
    # Use the real profiles (already on disk) and write to tmp_path
    profiles = sd._load_profiles()
    data = sd.build_chart_data(profiles)
    html = sd.render_html(data)
    out = tmp_path / "segmentation_dashboard.html"
    out.write_text(html, encoding="utf-8")
    assert out.exists()
    assert len(out.read_text()) > 5000
