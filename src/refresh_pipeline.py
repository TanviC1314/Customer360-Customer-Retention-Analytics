"""End-to-end data refresh pipeline (Phase 2, enhancement 9).

Runs the full pipeline in sequence, with timing and status reporting:
  1. Data cleaning           (src/data_cleaning.py)
  2. Feature engineering     (src/feature_engineering.py)
  3. Model training + CV     (src/model_training.py)
  4. Model evaluation        (src/model_evaluation.py)
  5. Load to PostgreSQL      (src/load_to_postgres.py)   — skipped if DB unavailable
  6. Export dashboard data   (src/export_dashboard_data.py)
  7. K-Means segmentation    (src/segmentation.py)
  8. SHAP explanations       (src/explainability.py)
  9. Per-customer LTV        (src/customer_ltv.py)
  10. Retention scoring      (src/retention_scoring.py)
  11. Per-customer explanations (src/customer_explanations.py)

Each step is called through its ``main()`` function so changes to individual
modules are automatically picked up.  Steps that fail are logged and skipped
rather than halting the whole run; the final summary shows what succeeded.

    python -m src.refresh_pipeline
    python -m src.refresh_pipeline --skip-db      # skip step 5 without trying
    python -m src.refresh_pipeline --only 1,2,3   # run only listed steps (1-based)
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Step:
    number: int
    name: str
    fn: Callable
    requires_db: bool = False
    result: str = "pending"
    elapsed: float = 0.0
    error: str = ""


def _make_steps() -> list[Step]:
    # Lazy imports so individual steps can be run without loading everything
    from . import (
        data_cleaning,
        feature_engineering,
        model_training,
        model_evaluation,
        export_dashboard_data,
        segmentation,
        explainability,
        customer_ltv,
        retention_scoring,
        customer_explanations,
    )

    def _run_cleaning():
        from . import config
        import pandas as pd
        df = data_cleaning.load_raw_data()
        clean, _ = data_cleaning.clean_data(df)
        clean.to_csv(config.CLEAN_FILE, index=False)

    def _run_features():
        from . import config
        import pandas as pd
        df = pd.read_csv(config.CLEAN_FILE)
        out = feature_engineering.engineer_features(df)
        out.to_csv(config.FEATURES_FILE, index=False)

    def _run_dashboard_export():
        from . import config
        import pandas as pd
        df = model_training.load_modelling_data()
        X, y = feature_engineering.get_feature_matrix(df)
        X_train, X_test, y_train, y_test = feature_engineering.split_data(X, y)
        models = model_training.get_models(y_train)
        import joblib
        model_path = config.MODELS_DIR / "churn_models.joblib"
        if model_path.exists():
            fitted = joblib.load(model_path)["models"]
        else:
            fitted = model_training.fit_models(models, X_train, y_train)
        from . import model_evaluation as me
        cv = model_training.cross_validate_models(models, X_train, y_train)
        champion = model_training.select_champion(cv)
        export_dashboard_data.main()

    steps = [
        Step(1, "Data cleaning", _run_cleaning),
        Step(2, "Feature engineering", _run_features),
        Step(3, "Model training + CV", model_training.main),
        Step(4, "Model evaluation", model_evaluation.main),
        Step(5, "Load to PostgreSQL", _db_load, requires_db=True),
        Step(6, "Export dashboard data", _run_dashboard_export),
        Step(7, "K-Means segmentation", segmentation.main),
        Step(8, "SHAP global explanations", lambda: explainability.main(batch=True)),
        Step(9, "Customer LTV estimation", customer_ltv.main),
        Step(10, "Retention scoring", retention_scoring.main),
        Step(11, "Per-customer explanations", customer_explanations.main),
    ]
    return steps


def _db_load() -> None:
    """Try to load data into PostgreSQL; raises on failure."""
    from . import load_to_postgres
    load_to_postgres.main()


def run_pipeline(
    skip_db: bool = False,
    only: list[int] | None = None,
) -> list[Step]:
    steps = _make_steps()
    total = len(steps)

    print(f"\n{'='*60}")
    print(f"Customer360 refresh pipeline — {total} steps")
    print(f"{'='*60}")

    for step in steps:
        if only and step.number not in only:
            step.result = "skipped (not in --only list)"
            continue
        if skip_db and step.requires_db:
            step.result = "skipped (--skip-db)"
            continue

        print(f"\n[{step.number}/{total}] {step.name}…")
        t0 = time.time()
        try:
            step.fn()
            step.elapsed = time.time() - t0
            step.result = "ok"
            print(f"      ✓ done in {step.elapsed:.1f}s")
        except Exception as exc:
            step.elapsed = time.time() - t0
            step.result = "FAILED"
            step.error = str(exc)
            print(f"      ✗ FAILED in {step.elapsed:.1f}s: {exc}", file=sys.stderr)
            # Print traceback but keep going
            traceback.print_exc()

    _print_summary(steps)
    return steps


def _print_summary(steps: list[Step]) -> None:
    print(f"\n{'='*60}")
    print("Pipeline summary")
    print(f"{'='*60}")
    ok = failed = skipped = 0
    for s in steps:
        icon = {"ok": "✓", "FAILED": "✗"}.get(s.result, "-")
        time_str = f"{s.elapsed:.1f}s" if s.elapsed else ""
        note = f" — {s.error}" if s.error else ""
        print(f"  {icon}  [{s.number:2d}] {s.name:<36} {s.result}  {time_str}{note}")
        if s.result == "ok":
            ok += 1
        elif s.result == "FAILED":
            failed += 1
        else:
            skipped += 1
    print(f"\n  {ok} succeeded, {failed} failed, {skipped} skipped")
    if failed:
        print("  Re-run failed steps with: --only " + ",".join(
            str(s.number) for s in steps if s.result == "FAILED"
        ))


def main(skip_db: bool = False, only: list[int] | None = None) -> None:
    steps = run_pipeline(skip_db=skip_db, only=only)
    n_failed = sum(1 for s in steps if s.result == "FAILED")
    sys.exit(n_failed)  # non-zero exit code if any step failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full Customer360 data pipeline.")
    parser.add_argument("--skip-db", action="store_true", help="Skip the PostgreSQL load step")
    parser.add_argument("--only", default=None,
                        help="Comma-separated step numbers to run (e.g. --only 1,2,6)")
    args = parser.parse_args()
    only_list = [int(x) for x in args.only.split(",")] if args.only else None
    main(skip_db=args.skip_db, only=only_list)
