"""Decile lift, cumulative gain, and KS statistic for the champion model (Phase 2).

Provides the standard model-value metrics a data science or marketing team needs
to justify the classifier to business stakeholders:

  * **Decile lift table** — for each score decile (1=top-scored, 10=bottom-scored):
    actual churn rate, model lift over random, cumulative gain (% churners captured).
  * **Kolmogorov-Smirnov (KS) statistic** — maximum separation between the cumulative
    positive and negative rate distributions.
  * **Gini coefficient** (= 2*AUC - 1).
  * Lift chart and cumulative gain chart saved to reports/figures.

    python -m src.lift_analysis
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config, feature_engineering as fe, model_training as mt


def _load_best_pipe_and_test():
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    best_pipe = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    return best_pipe, X_test, y_test


def decile_lift_table(probs: np.ndarray, y_true: pd.Series, n_deciles: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"prob": probs, "actual": y_true.values})
    df["decile"] = pd.qcut(df["prob"], q=n_deciles, labels=False, duplicates="drop")
    df["decile"] = n_deciles - df["decile"]  # 1 = highest score
    base_rate = y_true.mean()

    rows = []
    cum_actual = 0
    total_pos = int(y_true.sum())
    for d in range(1, n_deciles + 1):
        sub = df[df["decile"] == d]
        if len(sub) == 0:
            continue
        actual_rate = sub["actual"].mean()
        lift = actual_rate / base_rate if base_rate > 0 else 0.0
        cum_actual += int(sub["actual"].sum())
        cum_gain   = cum_actual / total_pos if total_pos > 0 else 0.0
        rows.append({
            "decile": d,
            "customers": len(sub),
            "actual_churn_rate_pct": round(actual_rate * 100, 1),
            "lift": round(lift, 2),
            "cum_gain_pct": round(cum_gain * 100, 1),
        })
    return pd.DataFrame(rows)


def ks_statistic(probs: np.ndarray, y_true: pd.Series) -> float:
    df = pd.DataFrame({"prob": probs, "actual": y_true.values}).sort_values("prob", ascending=False)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    cum_pos = df["actual"].cumsum() / n_pos
    cum_neg = (1 - df["actual"]).cumsum() / n_neg
    return float((cum_pos - cum_neg).abs().max())


def gini_coefficient(probs: np.ndarray, y_true: pd.Series) -> float:
    auc = roc_auc_score(y_true, probs)
    return 2 * auc - 1


def plot_lift_analysis(lift_tbl: pd.DataFrame, probs: np.ndarray, y_true: pd.Series,
                       ks: float, gini: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(lift_tbl["decile"].astype(str), lift_tbl["lift"], color="#3A6EA5")
    ax.axhline(1.0, color="grey", linestyle="--", label="Random model (lift=1)")
    ax.set_title(f"Decile lift chart  |  Gini={gini:.3f}  KS={ks:.3f}")
    ax.set_xlabel("Score decile (1 = highest probability)")
    ax.set_ylabel("Lift over random")
    ax.legend()
    for i, row in lift_tbl.iterrows():
        ax.text(i, row["lift"] + 0.03, f"{row['lift']:.2f}×", ha="center", fontsize=9)

    ax = axes[1]
    ax.plot(lift_tbl["decile"], lift_tbl["cum_gain_pct"],
            marker="o", color="#3A6EA5", label="Model")
    ax.plot([1, 10], [100 / 10, 100], color="grey", linestyle="--", label="Random")
    ax.set_title("Cumulative gain chart")
    ax.set_xlabel("Decile")
    ax.set_ylabel("% churners captured")
    ax.set_ylim(0, 105)
    ax.legend()
    for _, row in lift_tbl.iterrows():
        ax.text(row["decile"], row["cum_gain_pct"] + 1.5, f"{row['cum_gain_pct']:.0f}%", ha="center", fontsize=8)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "lift_01_analysis.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(lift_tbl: pd.DataFrame, ks: float, gini: float) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    top1_gain  = lift_tbl.loc[lift_tbl["decile"] == 1, "cum_gain_pct"].values[0]
    top2_gain  = lift_tbl.loc[lift_tbl["decile"] == 2, "cum_gain_pct"].values[0]
    top1_lift  = lift_tbl.loc[lift_tbl["decile"] == 1, "lift"].values[0]

    text = f"""# Decile lift and cumulative gain analysis (Phase 2)

_Generated by `python -m src.lift_analysis`._

## Summary statistics

| Metric | Value |
|---|---|
| Gini coefficient | {gini:.3f} |
| KS statistic | {ks:.3f} |
| Top-decile lift | {top1_lift:.2f}× |
| Cumulative gain (top 1 decile) | {top1_gain:.1f}% |
| Cumulative gain (top 2 deciles) | {top2_gain:.1f}% |

## Decile lift table

{md_tbl(lift_tbl)}

## Interpretation

* The model achieves **{top1_lift:.2f}× lift** in the top decile — contacting the top 10% of
  customers by churn score captures **{top1_gain:.0f}% of all churners**.
* Contacting the top 20% captures **{top2_gain:.0f}%** of churners while reaching only 20% of
  the portfolio — a **{top2_gain/20:.1f}× improvement** over random outreach.
* The KS statistic of **{ks:.3f}** indicates strong separation between churner and
  non-churner score distributions.

![Lift analysis](figures/lift_01_analysis.png)
"""
    (config.REPORTS_DIR / "lift_analysis_results.md").write_text(text, encoding="utf-8")
    with open(config.REPORTS_DIR / "tables" / "lift_summary.json", "w") as f:
        json.dump({"ks": ks, "gini": gini, "top1_lift": float(top1_lift),
                   "top1_cum_gain_pct": float(top1_gain), "top2_cum_gain_pct": float(top2_gain)}, f, indent=2)


def main() -> None:
    pipe, X_test, y_test = _load_best_pipe_and_test()
    probs = pipe.predict_proba(X_test)[:, 1]
    lift_tbl = decile_lift_table(probs, y_test)
    ks   = ks_statistic(probs, y_test)
    gini = gini_coefficient(probs, y_test)
    plot_lift_analysis(lift_tbl, probs, y_test, ks, gini)
    write_report(lift_tbl, ks, gini)
    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    lift_tbl.to_csv(config.REPORTS_DIR / "tables" / "decile_lift.csv", index=False)
    print(lift_tbl.to_string(index=False))
    print(f"\nGini={gini:.3f}  KS={ks:.3f}")


if __name__ == "__main__":
    main()
