"""Tests for src/refresh_pipeline.py (pipeline orchestrator, Phase 2 enhancement 9)."""

from __future__ import annotations

import pytest

from src import refresh_pipeline as rp


def test_make_steps_returns_eleven_steps():
    steps = rp._make_steps()
    assert len(steps) == 11
    numbers = [s.number for s in steps]
    assert numbers == list(range(1, 12))


def test_all_steps_have_names_and_callables():
    for step in rp._make_steps():
        assert step.name and len(step.name) > 0
        assert callable(step.fn)


def test_only_step_5_requires_db():
    db_steps = [s for s in rp._make_steps() if s.requires_db]
    assert len(db_steps) == 1
    assert db_steps[0].number == 5


def test_skip_db_skips_step_5():
    steps = rp.run_pipeline(skip_db=True, only=[5])
    db_step = next(s for s in steps if s.number == 5)
    assert "skip" in db_step.result.lower()


def test_only_filter_skips_non_listed_steps():
    steps = rp.run_pipeline(only=[9, 10])
    for s in steps:
        if s.number not in (9, 10):
            assert "skip" in s.result.lower()
        else:
            assert s.result in ("ok", "FAILED")


def test_successful_steps_have_elapsed_time():
    steps = rp.run_pipeline(only=[9, 10])
    for s in steps:
        if s.result == "ok":
            assert s.elapsed > 0


def test_step_dataclass_defaults():
    s = rp.Step(1, "Test", lambda: None)
    assert s.result == "pending"
    assert s.elapsed == 0.0
    assert s.error == ""
    assert not s.requires_db
