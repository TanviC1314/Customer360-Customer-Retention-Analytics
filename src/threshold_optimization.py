"""Optimal decision threshold selection for the churn classifier (Phase 2).

The default 0.5 threshold maximises accuracy but not business value.
This module finds:

  1. **F-beta threshold** — maximises F-beta (beta=2 weights recall 2× precision,
     because failing to identify a churner is twice as costly as a false alarm).
  2. **Cost-sensitive threshold** — minimises expected cost per customer where
     ``cost_fn`` (false negative cost) = $500, ``cost_fp`` (false positive cost) = $50.
  3. **Precision-recall curve** and threshold-vs-metric chart saved to reports/figures.

    python -m src.threshold_optimization
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config, model_training as mt

BETA = 2.0
COST_FN = 500.0  # cost of missing a churner ($)
COST_FP = 50.0   # cost of a false alarm ($)


def _load_model_and_data():
    """Return (pipeline, X_test, y_test) using the champion model."""
    from . import feature_engineering as fe
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    best_pipe = max(
        pipes.values(),
        key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]),
    )
    return best_pipe, X_test, y_test


def threshold_metrics_table(pipe, X_test: pd.DataFrame, y_test: pd.Series,
                             thresholds: np.ndarray | None = None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 181)
    probs = pipe.predict_proba(X_test)[:, 1]
    rows = []
    n = len(y_test)
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tp = int(((preds == 1) & (y_test == 1)).sum())
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        rows.append({
            "threshold": round(float(t), 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r) if p + r > 0 else 0.0, 4),
            "fbeta": round(fbeta_score(y_test, preds, beta=BETA, zero_division=0), 4),
            "cost_per_customer": round((tp * 0 + fp * COST_FP + fn * COST_FN) / n, 2),
        })
    return pd.DataFrame(rows)


def find_optimal_thresholds(metrics: pd.DataFrame) -> dict:
    fbeta_row = metrics.loc[metrics["fbeta"].idxmax()]
    cost_row  = metrics.loc[metrics["cost_per_customer"].idxmin()]
    return {
        "fbeta_threshold": float(fbeta_row["threshold"]),
        "fbeta_value": float(fbeta_row["fbeta"]),
        "fbeta_precision": float(fbeta_row["precision"]),
        "fbeta_recall": float(fbeta_row["recall"]),
        "cost_threshold": float(cost_row["threshold"]),
        "cost_per_customer": float(cost_row["cost_per_customer"]),
        "cost_precision": float(cost_row["precision"]),
        "cost_recall": float(cost_row["recall"]),
        "default_threshold": 0.5,
        "default_fbeta": float(metrics.loc[(metrics["threshold"] - 0.5).abs().idxmin(), "fbeta"]),
        "default_cost": float(metrics.loc[(metrics["threshold"] - 0.5).abs().idxmin(), "cost_per_customer"]),
    }


def plot_threshold_analysis(metrics: pd.DataFrame, optimal: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(metrics["threshold"], metrics["precision"], label="Precision", color="#3A6EA5")
    ax.plot(metrics["threshold"], metrics["recall"],    label="Recall",    color="#D1495B")
    ax.plot(metrics["threshold"], metrics["f1"],        label="F1",        color="#F4A261", linestyle="--")
    ax.plot(metrics["threshold"], metrics["fbeta"],     label=f"F{BETA:.0f}", color="#2D6A4F", linewidth=2)
    ax.axvline(optimal["fbeta_threshold"], color="#2D6A4F", linestyle=":", alpha=0.7,
               label=f"Best F{BETA:.0f} = {optimal['fbeta_threshold']:.2f}")
    ax.axvline(0.5, color="grey", linestyle=":", alpha=0.5, label="Default 0.50")
    ax.set_title(f"Metrics vs threshold (F{BETA:.0f} optimised)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.set_xlim(0.05, 0.95)

    ax = axes[1]
    ax.plot(metrics["threshold"], metrics["cost_per_customer"], color="#D1495B", linewidth=2)
    ax.axvline(optimal["cost_threshold"], color="#D1495B", linestyle=":",
               label=f"Min cost @ {optimal['cost_threshold']:.2f} (${optimal['cost_per_customer']:.0f}/cust)")
    ax.axvline(0.5, color="grey", linestyle=":", alpha=0.5, label=f"Default (${optimal['default_cost']:.0f}/cust)")
    ax.set_title(f"Expected cost per customer\n(FN=${COST_FN:.0f}, FP=${COST_FP:.0f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Cost per customer ($)")
    ax.legend(fontsize=9)
    ax.set_xlim(0.05, 0.95)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "threshold_01_analysis.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(optimal: dict) -> None:
    text = f"""# Decision threshold optimisation (Phase 2)

_Generated by `python -m src.threshold_optimization`._

## Setup

| Parameter | Value |
|---|---|
| Default threshold | {optimal['default_threshold']} |
| False-negative cost | ${COST_FN:.0f} (missed churner) |
| False-positive cost | ${COST_FP:.0f} (unnecessary outreach) |
| F-beta β | {BETA:.0f} (recall weighted 2× precision) |

## Optimal thresholds

| Method | Threshold | Precision | Recall | F{BETA:.0f} / Cost |
|---|---|---|---|---|
| Default (0.5) | 0.50 | — | — | F{BETA:.0f}={optimal['default_fbeta']:.3f} / ${optimal['default_cost']:.0f}/cust |
| F{BETA:.0f}-optimal | {optimal['fbeta_threshold']:.2f} | {optimal['fbeta_precision']:.3f} | {optimal['fbeta_recall']:.3f} | {optimal['fbeta_value']:.3f} |
| Cost-optimal | {optimal['cost_threshold']:.2f} | {optimal['cost_precision']:.3f} | {optimal['cost_recall']:.3f} | ${optimal['cost_per_customer']:.0f}/cust |

## Interpretation

* Lowering the threshold from 0.50 to **{optimal['fbeta_threshold']:.2f}** increases recall to
  {optimal['fbeta_recall']:.1%} (catching more churners) at a small precision cost — appropriate
  when intervention costs are low relative to churn losses.
* The cost-optimal threshold ({optimal['cost_threshold']:.2f}) minimises expected cost given the
  assumed FN/FP cost ratio of {COST_FN/COST_FP:.0f}:1. Adjust ``COST_FN`` / ``COST_FP`` in
  ``src/threshold_optimization.py`` to reflect your actual economics.

## Limitations

* Cost estimates are illustrative. Real FN and FP costs depend on intervention spend,
  customer LTV and discount offer size.
* These thresholds are computed on the held-out test set only; use cross-validation
  for a tighter estimate.

![Threshold analysis](figures/threshold_01_analysis.png)
"""
    (config.REPORTS_DIR / "threshold_optimization_results.md").write_text(text, encoding="utf-8")
    with open(config.REPORTS_DIR / "tables" / "threshold_optimal.json", "w") as f:
        json.dump(optimal, f, indent=2)


def main() -> None:
    pipe, X_te, y_te = _load_model_and_data()
    metrics = threshold_metrics_table(pipe, X_te, y_te)
    optimal = find_optimal_thresholds(metrics)
    plot_threshold_analysis(metrics, optimal)
    write_report(optimal)
    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.REPORTS_DIR / "tables" / "threshold_metrics.csv", index=False)
    print(f"F{BETA:.0f}-optimal threshold: {optimal['fbeta_threshold']:.2f}  "
          f"(recall={optimal['fbeta_recall']:.3f}, precision={optimal['fbeta_precision']:.3f})")
    print(f"Cost-optimal threshold:  {optimal['cost_threshold']:.2f}  "
          f"(${optimal['cost_per_customer']:.0f}/customer)")


if __name__ == "__main__":
    main()
