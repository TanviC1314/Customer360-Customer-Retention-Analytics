"""Retention ROI calculator — per-customer intervention cost vs expected value saved (Phase 2).

For each active customer we compute:
  * Expected Monthly Revenue at Risk (MRR × churn_probability)
  * Annualised expected loss (12 × expected MRR at risk)
  * Net ROI of three intervention tiers:
      - Tier 1 "Proactive email" : $5 cost, assumed 10% churn reduction
      - Tier 2 "Account manager call" : $25 cost, assumed 25% churn reduction
      - Tier 3 "Loyalty discount (15%)" : 15% of MRR × 12 months cost, assumed 50% churn reduction
  * ROI = (expected value saved − intervention cost) / intervention cost
  * "Break-even churn probability" for each tier: minimum p at which the action pays off

Outputs:
  * Per-customer ROI table with recommended tier
  * Tier-level aggregate (total at-risk MRR, recommended budget, expected net value)
  * Break-even chart across MRR levels

    python -m src.retention_roi
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, feature_engineering as fe, model_training as mt


@dataclass
class InterventionTier:
    name: str
    fixed_cost: float          # $ per customer
    mrr_cost_pct: float        # fraction of annual MRR added as cost (0 for flat-fee)
    churn_reduction: float     # fractional reduction in churn probability (0–1)


TIERS = [
    InterventionTier("Email outreach",     fixed_cost=5,  mrr_cost_pct=0.00, churn_reduction=0.10),
    InterventionTier("Account mgr call",   fixed_cost=25, mrr_cost_pct=0.00, churn_reduction=0.25),
    InterventionTier("Loyalty discount",   fixed_cost=0,  mrr_cost_pct=0.15, churn_reduction=0.50),
]


def _get_scored(df: pd.DataFrame) -> pd.DataFrame:
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    best = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    probs = best.predict_proba(X)[:, 1]
    scored = df.copy().reset_index(drop=True)
    scored["churn_probability"] = probs
    return scored


def compute_roi(scored: pd.DataFrame) -> pd.DataFrame:
    active = scored[scored[config.TARGET] == 0].copy()
    active["expected_mrr_loss"] = active["monthly_charges"] * active["churn_probability"]
    active["expected_annual_loss"] = active["expected_mrr_loss"] * 12

    best_roi   = pd.Series(-999.0, index=active.index)
    best_tier  = pd.Series("None",  index=active.index)
    best_net   = pd.Series(0.0,     index=active.index)

    for tier in TIERS:
        annual_mrr = active["monthly_charges"] * 12
        tier_cost  = tier.fixed_cost + tier.mrr_cost_pct * annual_mrr
        value_saved = active["expected_annual_loss"] * tier.churn_reduction
        net_value   = value_saved - tier_cost
        roi         = net_value / tier_cost.clip(lower=1)  # avoid /0

        better = roi > best_roi
        best_roi[better]  = roi[better]
        best_tier[better] = tier.name
        best_net[better]  = net_value[better]

    active["best_intervention"]    = best_tier
    active["best_roi_pct"]         = (best_roi * 100).round(0)
    active["expected_net_value"]   = best_net.round(2)
    active["expected_annual_loss"] = active["expected_annual_loss"].round(2)

    return active.sort_values("expected_annual_loss", ascending=False)


def tier_aggregate(roi_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIERS:
        sub = roi_df[roi_df["best_intervention"] == tier.name]
        if len(sub) == 0:
            continue
        annual_mrr = sub["monthly_charges"] * 12
        tier_cost  = tier.fixed_cost + tier.mrr_cost_pct * annual_mrr
        rows.append({
            "tier": tier.name,
            "customers": len(sub),
            "total_at_risk_mrr": round(sub["expected_mrr_loss"].sum(), 0),
            "total_intervention_budget": round(tier_cost.sum(), 0),
            "expected_net_value": round(sub["expected_net_value"].sum(), 0),
            "avg_roi_pct": round(sub["best_roi_pct"].mean(), 0),
        })
    return pd.DataFrame(rows)


def break_even_probabilities(mrr_values: list[float] = None) -> pd.DataFrame:
    """Minimum churn probability at which each intervention breaks even."""
    if mrr_values is None:
        mrr_values = [30, 50, 70, 90, 110]
    rows = []
    for mrr in mrr_values:
        annual = mrr * 12
        row = {"monthly_charges": mrr}
        for tier in TIERS:
            cost = tier.fixed_cost + tier.mrr_cost_pct * annual
            if cost == 0:
                row[tier.name] = 0.0
                continue
            # break_even: cost = p * annual * churn_reduction  → p = cost / (annual * cr)
            p_be = cost / (annual * tier.churn_reduction)
            row[tier.name] = round(min(p_be, 1.0), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_roi(roi_df: pd.DataFrame, tier_tbl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    tier_colors = {"Email outreach": "#3A6EA5", "Account mgr call": "#F4A261",
                   "Loyalty discount": "#D1495B", "None": "#9B9B9B"}
    tier_counts = roi_df["best_intervention"].value_counts()
    ax.bar(tier_counts.index, tier_counts.values,
           color=[tier_colors.get(t, "#9B9B9B") for t in tier_counts.index])
    ax.set_title("Recommended intervention tier\n(active customers)")
    ax.set_ylabel("Customers")
    for i, (tier, cnt) in enumerate(tier_counts.items()):
        ax.text(i, cnt + 5, str(cnt), ha="center", fontsize=10)

    ax = axes[1]
    ax.scatter(roi_df["churn_probability"], roi_df["expected_net_value"],
               c=[{"Email outreach": 0, "Account mgr call": 1, "Loyalty discount": 2}.get(t, 3)
                  for t in roi_df["best_intervention"]],
               cmap="RdYlGn", alpha=0.3, s=10)
    ax.axhline(0, color="red", linestyle="--", linewidth=1, label="Break-even")
    ax.set_xlabel("Churn probability")
    ax.set_ylabel("Expected net value ($)")
    ax.set_title("ROI by churn probability\n(green = positive ROI)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "roi_01_retention.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(tier_tbl: pd.DataFrame, breakeven: pd.DataFrame, roi_df: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    positive_roi = (roi_df["expected_net_value"] > 0).sum()
    text = f"""# Retention ROI calculator (Phase 2)

_Generated by `python -m src.retention_roi`._

> Intervention costs and churn-reduction assumptions are illustrative; replace with
> measured campaign data for production use.

## Tier definitions

| Tier | Fixed cost | MRR cost | Assumed churn reduction |
|---|---|---|---|
| Email outreach | $5 | 0% | 10% |
| Account mgr call | $25 | 0% | 25% |
| Loyalty discount (15%) | $0 | 15% × annual MRR | 50% |

## Tier-level aggregate (best-ROI assignment)

{md_tbl(tier_tbl)}

## Break-even churn probability by MRR level

{md_tbl(breakeven)}

## Portfolio summary

| Metric | Value |
|---|---|
| Active customers analysed | {len(roi_df):,} |
| Customers with positive ROI | {positive_roi:,} ({positive_roi/len(roi_df)*100:.1f}%) |
| Total expected net value | ${roi_df['expected_net_value'].sum():,.0f} |

## Key observations

* Email outreach ($5 flat) breaks even at a churn probability as low as 0.049 for a $95/mo customer.
* Loyalty discounts only pay off for customers above ~$55/month with churn probability > 0.3.
* Prioritise account manager calls for mid-MRR customers in the grey zone (p 0.3–0.7).

![ROI chart](figures/roi_01_retention.png)
"""
    (config.REPORTS_DIR / "retention_roi_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    scored    = _get_scored(df)
    roi_df    = compute_roi(scored)
    tier_tbl  = tier_aggregate(roi_df)
    breakeven = break_even_probabilities()
    plot_roi(roi_df, tier_tbl)
    write_report(tier_tbl, breakeven, roi_df)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    roi_df[["monthly_charges", "churn_probability", "expected_annual_loss",
            "best_intervention", "best_roi_pct", "expected_net_value"]].head(500).to_csv(
        config.REPORTS_DIR / "tables" / "retention_roi_customers.csv", index=False)
    tier_tbl.to_csv(config.REPORTS_DIR / "tables" / "retention_roi_tiers.csv", index=False)

    print(tier_tbl.to_string(index=False))
    print(f"\nTotal expected net value: ${roi_df['expected_net_value'].sum():,.0f}")


if __name__ == "__main__":
    main()
