"""Model monitoring baseline — capture reference metrics for drift detection (Phase 2).

Records training-time statistics that future monitoring jobs can compare against
to detect data drift or model degradation:

  1. **Feature distribution baseline** — mean and std for numeric features,
     value counts for categorical features.
  2. **Prediction distribution baseline** — mean, std, percentiles of churn_probability.
  3. **Performance baseline** — AUC, Gini, KS on the held-out test set.
  4. **Population stability index (PSI)** helper — given a new batch of predictions,
     computes PSI vs the baseline; PSI > 0.2 is considered significant drift.

Baseline is saved as JSON to ``reports/tables/model_monitoring_baseline.json``.

    python -m src.model_monitoring
"""

from __future__ import annotations

import datetime
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config, feature_engineering as fe, model_training as mt

NUM_FEATURES = ["tenure_months", "monthly_charges", "total_charges", "num_addon_services"]
CAT_FEATURES = ["contract", "internet_service", "payment_method"]
PRED_PERCENTILES = [5, 10, 25, 50, 75, 90, 95]
PSI_BUCKETS = 10


def _feature_baseline(df: pd.DataFrame) -> dict:
    baseline = {}
    for col in NUM_FEATURES:
        if col in df.columns:
            vals = df[col].dropna().astype(float)
            baseline[col] = {
                "type": "numeric",
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std()), 4),
                "min": round(float(vals.min()), 4),
                "max": round(float(vals.max()), 4),
                "p25": round(float(vals.quantile(0.25)), 4),
                "p50": round(float(vals.quantile(0.50)), 4),
                "p75": round(float(vals.quantile(0.75)), 4),
            }
    for col in CAT_FEATURES:
        if col in df.columns:
            vc = df[col].value_counts(normalize=True).round(4).to_dict()
            baseline[col] = {"type": "categorical", "distribution": vc}
    return baseline


def _prediction_baseline(probs: np.ndarray) -> dict:
    pcts = {f"p{p}": round(float(np.percentile(probs, p)), 4) for p in PRED_PERCENTILES}
    return {
        "mean": round(float(probs.mean()), 4),
        "std": round(float(probs.std()), 4),
        **pcts,
    }


def _performance_baseline(probs: np.ndarray, y_true: pd.Series) -> dict:
    auc  = roc_auc_score(y_true, probs)
    gini = 2 * auc - 1
    # KS statistic
    df = pd.DataFrame({"p": probs, "y": y_true.values}).sort_values("p", ascending=False)
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    ks = float((df["y"].cumsum() / n_pos - (1 - df["y"]).cumsum() / n_neg).abs().max())
    preds = (probs >= 0.5).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall    = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {
        "auc": round(float(auc), 4),
        "gini": round(gini, 4),
        "ks": round(ks, 4),
        "precision_at_05": round(precision, 4),
        "recall_at_05": round(recall, 4),
        "threshold": 0.5,
    }


def compute_psi(baseline_probs: np.ndarray, new_probs: np.ndarray,
                n_buckets: int = PSI_BUCKETS) -> float:
    """Population Stability Index between two probability arrays."""
    edges = np.percentile(baseline_probs, np.linspace(0, 100, n_buckets + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6

    def bucket_fracs(arr: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(arr, bins=edges)
        fracs = counts / counts.sum()
        fracs = np.where(fracs == 0, 1e-4, fracs)  # avoid log(0)
        return fracs

    base_f = bucket_fracs(baseline_probs)
    new_f  = bucket_fracs(new_probs)
    psi = float(np.sum((new_f - base_f) * np.log(new_f / base_f)))
    return round(psi, 4)


def build_baseline(pipe, X_train: pd.DataFrame, X_test: pd.DataFrame,
                   y_test: pd.Series, df_full: pd.DataFrame) -> dict:
    probs = pipe.predict_proba(X_test)[:, 1]
    return {
        "created_at": str(datetime.date.today()),
        "model": type(pipe.named_steps["model"]).__name__,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "feature_baseline": _feature_baseline(df_full),
        "prediction_baseline": _prediction_baseline(probs),
        "performance_baseline": _performance_baseline(probs, y_test),
    }


def write_report(baseline: dict) -> None:
    perf = baseline["performance_baseline"]
    pred = baseline["prediction_baseline"]
    text = f"""# Model monitoring baseline (Phase 2)

_Captured on {baseline['created_at']} by `python -m src.model_monitoring`._

## Model

| Parameter | Value |
|---|---|
| Model class | {baseline['model']} |
| Train size | {baseline['train_size']:,} |
| Test size | {baseline['test_size']:,} |

## Performance baseline (test set)

| Metric | Baseline | Alert threshold |
|---|---|---|
| AUC | {perf['auc']:.4f} | < {perf['auc'] - 0.03:.4f} |
| Gini | {perf['gini']:.4f} | < {perf['gini'] - 0.05:.4f} |
| KS | {perf['ks']:.4f} | < {perf['ks'] - 0.05:.4f} |
| Precision @ 0.5 | {perf['precision_at_05']:.4f} | — |
| Recall @ 0.5 | {perf['recall_at_05']:.4f} | — |

## Prediction distribution baseline

| Percentile | Value |
|---|---|
| Mean ± std | {pred['mean']:.3f} ± {pred['std']:.3f} |
| p5 / p95 | {pred['p5']:.3f} / {pred['p95']:.3f} |
| Median (p50) | {pred['p50']:.3f} |

## PSI alert levels

| PSI | Interpretation |
|---|---|
| < 0.10 | No significant change |
| 0.10 – 0.20 | Minor shift — monitor |
| > 0.20 | Significant drift — investigate / retrain |

Baseline JSON saved to `reports/tables/model_monitoring_baseline.json`.
"""
    (config.REPORTS_DIR / "model_monitoring_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    best_pipe = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))

    baseline = build_baseline(best_pipe, X_train, X_test, y_test, df)
    write_report(baseline)
    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    with open(config.REPORTS_DIR / "tables" / "model_monitoring_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)
    perf = baseline["performance_baseline"]
    print(f"AUC={perf['auc']:.4f}  Gini={perf['gini']:.4f}  KS={perf['ks']:.4f}")
    print(f"Baseline JSON → {config.REPORTS_DIR / 'tables' / 'model_monitoring_baseline.json'}")


if __name__ == "__main__":
    main()
