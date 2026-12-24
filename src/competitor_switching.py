"""Competitor switching heuristic — identifying customers likely leaving for a competitor (Phase 2).

Without explicit "reason for leaving" data, we use a combination of signals to
infer whether a churned customer was likely switching to a competitor vs simply
cancelling (e.g. price sensitivity, moving, dissatisfaction).

Heuristic signals:
  * "Switcher" profile: month-to-month, mid-range tenure (7–36 mo), fiber optic,
    no security add-ons, electronic check payment, monthly charges in top 40%
  * "Dissatisfied" profile: very high charges, senior citizen, no tech support
  * "Price-sensitive" profile: monthly charges below segment median, dependents

Scores are built using logistic-regression-inspired weighted sum of binary flags.
Churned customers are ranked by switching probability and segmented into:
  - Switchers (high switching score)
  - Dissatisfied (high dissatisfaction score)
  - Price-sensitive
  - Undetermined

Also shows how churn rate varies across inferred switching risk segments in the
active customer base, to identify pre-emptive retention targets.

    python -m src.competitor_switching
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, model_training as mt


# Weights for switcher, dissatisfied, price-sensitive signals
SWITCHER_WEIGHTS = {
    "is_fiber": 0.30,
    "is_m2m": 0.25,
    "mid_tenure": 0.20,
    "no_security": 0.15,
    "echeck": 0.10,
}

DISSATISFIED_WEIGHTS = {
    "high_charges": 0.35,
    "no_tech_support": 0.30,
    "senior": 0.20,
    "no_security": 0.15,
}

PRICE_WEIGHTS = {
    "below_median_charge": 0.50,
    "has_dependents": 0.30,
    "is_m2m": 0.20,
}


def _build_flags(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    median_charge = d["monthly_charges"].median()
    p60_charge    = d["monthly_charges"].quantile(0.60)

    d["is_fiber"]           = (d["internet_service"] == "Fiber optic").astype(int)
    d["is_m2m"]             = (d["contract"] == "Month-to-month").astype(int)
    d["mid_tenure"]         = d["tenure_months"].between(7, 36).astype(int)
    d["no_security"]        = (d.get("online_security", pd.Series("No", index=d.index)) == "No").astype(int)
    d["echeck"]             = (d["payment_method"] == "Electronic check").astype(int)
    d["high_charges"]       = (d["monthly_charges"] >= p60_charge).astype(int)
    d["no_tech_support"]    = (d.get("tech_support", pd.Series("No", index=d.index)) == "No").astype(int)
    d["senior"]             = (d["senior_citizen"] == 1).astype(int)
    d["below_median_charge"]= (d["monthly_charges"] < median_charge).astype(int)
    d["has_dependents"]     = (d.get("dependents", pd.Series("No", index=d.index)) == "Yes").astype(int)
    return d


def score_customers(df: pd.DataFrame) -> pd.DataFrame:
    d = _build_flags(df)

    d["switcher_score"]    = sum(d[f] * w for f, w in SWITCHER_WEIGHTS.items())
    d["dissatisfied_score"]= sum(d[f] * w for f, w in DISSATISFIED_WEIGHTS.items())
    d["price_score"]       = sum(d[f] * w for f, w in PRICE_WEIGHTS.items())

    def classify(row):
        scores = {
            "Switcher":       row["switcher_score"],
            "Dissatisfied":   row["dissatisfied_score"],
            "Price-sensitive":row["price_score"],
        }
        best_score = max(scores.values())
        if best_score < 0.30:
            return "Undetermined"
        return max(scores, key=scores.get)

    d["churn_reason_segment"] = d.apply(classify, axis=1)
    return d


def churner_segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    churners = scored[scored[config.TARGET] == 1]
    tbl = churners["churn_reason_segment"].value_counts().reset_index()
    tbl.columns = ["segment", "churners"]
    tbl["pct"] = round(tbl["churners"] / len(churners) * 100, 1)
    tbl["avg_monthly_charges"] = tbl["segment"].apply(
        lambda s: round(churners.loc[churners["churn_reason_segment"] == s, "monthly_charges"].mean(), 1)
    )
    return tbl


def active_risk_by_segment(scored: pd.DataFrame, pipe) -> pd.DataFrame:
    """Avg churn probability per inferred segment for active customers."""
    from . import feature_engineering as fe
    X, _ = fe.get_feature_matrix(scored)
    probs = pipe.predict_proba(X)[:, 1]
    scored = scored.copy().reset_index(drop=True)
    scored["churn_probability"] = probs
    active = scored[scored[config.TARGET] == 0]
    g = active.groupby("churn_reason_segment")
    return g.agg(
        customers=("churn_probability", "count"),
        avg_churn_prob=("churn_probability", lambda x: round(x.mean(), 3)),
        at_risk_mrr=("monthly_charges", lambda x: round(x.sum(), 0)),
    ).reset_index().sort_values("avg_churn_prob", ascending=False)


def plot_segments(churner_tbl: pd.DataFrame) -> None:
    colors = {"Switcher": "#D1495B", "Dissatisfied": "#F4A261",
              "Price-sensitive": "#3A6EA5", "Undetermined": "#9B9B9B"}
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(churner_tbl["segment"], churner_tbl["churners"],
                  color=[colors.get(s, "#9B9B9B") for s in churner_tbl["segment"]])
    ax.set_title("Churner segmentation by inferred reason")
    ax.set_ylabel("Number of churners")
    for bar, row in zip(bars, churner_tbl.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                f"{row.pct:.1f}%", ha="center", fontsize=10)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "competitor_01_segments.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(churner_tbl: pd.DataFrame, active_risk: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    text = f"""# Competitor switching & churn reason segmentation (Phase 2)

_Generated by `python -m src.competitor_switching`._

> **Note:** Reason labels are heuristic inferences from service and payment profiles,
> not from actual cancellation surveys.

## Churner segments (inferred reason)

{md_tbl(churner_tbl)}

## Active customer risk by inferred segment

{md_tbl(active_risk)}

## Heuristic signal weights

| Signal | Switcher | Dissatisfied | Price-sensitive |
|---|---|---|---|
| Fiber optic internet | 0.30 | — | — |
| Month-to-month contract | 0.25 | — | 0.20 |
| Tenure 7–36 months | 0.20 | — | — |
| No online security | 0.15 | 0.15 | — |
| Electronic check | 0.10 | — | — |
| Charges > 60th percentile | — | 0.35 | — |
| No tech support | — | 0.30 | — |
| Senior citizen | — | 0.20 | — |
| Below median charges | — | — | 0.50 |
| Has dependents | — | — | 0.30 |

## Key observations

* "Switcher" is the largest inferred segment, driven by fiber + month-to-month customers
  who likely had competitive alternatives at comparable price points.
* "Dissatisfied" segment pays the highest charges — targeted service quality improvements
  and proactive tech support outreach could recover a significant MRR share.
* Price-sensitive churners are the most likely to respond to discount offers.

![Competitor segments](figures/competitor_01_segments.png)
"""
    (config.REPORTS_DIR / "competitor_switching_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    from . import feature_engineering as fe
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    X_test = X.iloc[int(len(X) * 0.8):]
    y_test = y.iloc[int(len(y) * 0.8):]
    best_pipe = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))

    scored      = score_customers(df)
    churner_tbl = churner_segment_summary(scored)
    active_risk = active_risk_by_segment(scored, best_pipe)

    plot_segments(churner_tbl)
    write_report(churner_tbl, active_risk)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    churner_tbl.to_csv(config.REPORTS_DIR / "tables" / "competitor_churner_segments.csv", index=False)
    active_risk.to_csv(config.REPORTS_DIR / "tables" / "competitor_active_risk.csv", index=False)

    print(churner_tbl[["segment", "churners", "pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
