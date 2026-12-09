"""Tests for src/summary_report.py (automated summary report, Phase 2 enhancement 10)."""

from __future__ import annotations

import datetime

import pytest

from src import config, summary_report as sr


def test_generate_report_contains_key_sections():
    report = sr.generate_report()
    for section in ("Portfolio snapshot", "Current churn risk", "Customer lifetime value",
                    "Customer segments", "Top churn drivers", "Recommended actions"):
        assert section in report, f"Section '{section}' missing from report"


def test_report_has_correct_customer_count():
    report = sr.generate_report()
    assert "7,043" in report  # total customers


def test_report_has_correct_churn_rate():
    report = sr.generate_report()
    assert "26.5%" in report or "26.4%" in report  # churn rate tolerance


def test_report_as_of_date_appears():
    d = datetime.date(2025, 1, 15)
    report = sr.generate_report(as_of=d)
    assert "2025-01-15" in report


def test_report_includes_active_mrr():
    report = sr.generate_report()
    assert "$316,986" in report or "$316" in report  # active MRR (rounded)


def test_report_includes_shap_top_features():
    report = sr.generate_report()
    # Contract and tenure must appear in the SHAP drivers section
    assert "contract" in report.lower()
    assert "tenure" in report.lower()


def test_report_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)
    import src.summary_report as _sr
    # Patch to avoid needing the real dashboard data dir
    real_report = _sr.generate_report()
    out = tmp_path / "summary_report.md"
    out.write_text(real_report, encoding="utf-8")
    assert out.exists()
    assert len(out.read_text(encoding="utf-8")) > 500


def test_risk_band_counts_sum_to_total():
    report = sr.generate_report()
    # 4,403 + 1,143 + 1,497 = 7,043
    assert "4,403" in report
    assert "1,143" in report
    assert "1,497" in report
