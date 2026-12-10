"""Tests for src/kpi_report.py."""
from __future__ import annotations
import datetime
import pytest
from src import kpi_report as kr


def test_collect_kpis_returns_dict():
    kpis = kr.collect_kpis()
    assert isinstance(kpis, dict)
    for key in ["n_total", "churn_rate_pct", "active_mrr", "mrr_at_risk"]:
        assert key in kpis


def test_customer_count():
    kpis = kr.collect_kpis()
    assert kpis["n_total"] == 7043


def test_churn_rate_range():
    kpis = kr.collect_kpis()
    assert 0 < kpis["churn_rate_pct"] < 100


def test_report_contains_key_sections():
    kpis   = kr.collect_kpis()
    report = kr.generate_kpi_report(kpis)
    for section in ["Portfolio", "Model performance", "Retention opportunity", "Customer health"]:
        assert section in report


def test_report_has_mrr():
    kpis   = kr.collect_kpis()
    report = kr.generate_kpi_report(kpis)
    assert "$316,986" in report or "$316" in report


def test_as_of_date_in_report():
    d = datetime.date(2025, 6, 1)
    kpis   = kr.collect_kpis(as_of=d)
    report = kr.generate_kpi_report(kpis)
    assert "2025-06-01" in report


def test_gini_and_ks_in_report():
    kpis   = kr.collect_kpis()
    report = kr.generate_kpi_report(kpis)
    assert "Gini" in report
    assert "KS" in report
