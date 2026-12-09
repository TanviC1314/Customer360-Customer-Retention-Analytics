"""Customer Lifetime Value estimation (Phase 2, enhancement 6).

LTV is estimated from observed and model-predicted quantities. No proprietary
customer-acquisition data is available, so only the revenue side is modelled.

Formula (per customer):
    expected_remaining_months = (1 - churn_probability) / churn_probability
        (geometric distribution: expected number of additional billing cycles before churn,
         given the model's one-period churn probability)
    historical_avg_monthly = total_charges / max(tenure_months, 1)
    estimated_ltv = historical_avg_monthly * expected_remaining_months

Limitations (stated in the report):
  * Churn probability is a snapshot estimate, not a survival curve.
  * No discount rate, acquisition cost, or upsell revenue is modelled.
  * Customers with churn_probability == 0 are capped at 120 expected months (10 years).
  * Results are relative rankings, not financial forecasts.

    python -m src.customer_ltv
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, feature_engineering as fe, model_training as mt

MAX_REMAINING_MONTHS = 120  # cap for near-zero churn probability


def estimate_ltv(
    df: pd.DataFrame,
    pipe,
) -> pd.DataFrame:
    """Return one row per customer with LTV components and the final estimate."""
    X, _ = fe.get_feature_matrix(df)
    churn_prob = pipe.predict_proba(X)[:, 1]

    # Historical average monthly spend
    historical_avg = np.where(
        df["tenure_months"] > 0,
        df["total_charges"] / df["tenure_months"],
        df["monthly_charges"],
    )

    # Geometric expected remaining months; cap at MAX to avoid near-inf for retained customers
    expected_remaining = np.minimum(
        np.where(churn_prob > 0, (1 - churn_prob) / churn_prob, MAX_REMAINING_MONTHS),
        MAX_REMAINING_MONTHS,
    )

    estimated_ltv = historical_avg * expected_remaining

    result = pd.DataFrame({
        config.ID_COL: df[config.ID_COL],
        "tenure_months": df["tenure_months"],
        "monthly_charges": df["monthly_charges"],
        "total_charges": df["total_charges"],
        "historical_avg_monthly": historical_avg.round(2),
        "churn_probability": churn_prob.round(4),
        "expected_remaining_months": expected_remaining.round(1),
        "estimated_ltv": estimated_ltv.round(2),
    })

    result["ltv_decile"] = pd.qcut(result["estimated_ltv"], q=10, labels=False, duplicates="drop") + 1
    return result.sort_values("estimated_ltv", ascending=False).reset_index(drop=True)


def ltv_by_segment(ltv_df: pd.DataFrame, segment_df: pd.DataFrame) -> pd.DataFrame:
    """LTV statistics by K-Means segment (if segmentation has been run)."""
    merged = ltv_df.merge(segment_df[[config.ID_COL, "cluster_name"]], on=config.ID_COL, how="left")
    if merged["cluster_name"].isna().all():
        return pd.DataFrame()
    g = merged.groupby("cluster_name")["estimated_ltv"]
    return pd.DataFrame({
        "segment": g.mean().index,
        "mean_ltv": g.mean().round(2).values,
        "median_ltv": g.median().round(2).values,
        "total_ltv": g.sum().round(2).values,
        "customers": g.count().values,
    }).sort_values("mean_ltv", ascending=False).reset_index(drop=True)


def plot_ltv_distribution(ltv_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(ltv_df["estimated_ltv"], bins=50, color="#3A6EA5", edgecolor="white", linewidth=0.5)
    axes[0].set_title("Distribution of estimated LTV")
    axes[0].set_xlabel("Estimated LTV (USD)")
    axes[0].set_ylabel("Customers")

    decile_means = ltv_df.groupby("ltv_decile")["estimated_ltv"].mean()
    axes[1].bar(decile_means.index, decile_means.values, color="#3A6EA5")
    axes[1].set_title("Mean estimated LTV by decile (1 = highest LTV)")
    axes[1].set_xlabel("LTV decile")
    axes[1].set_ylabel("Mean estimated LTV (USD)")

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "ltv_01_distribution.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(ltv_df: pd.DataFrame, seg_ltv: pd.DataFrame) -> None:
    total = ltv_df["estimated_ltv"].sum()
    mean = ltv_df["estimated_ltv"].mean()
    median = ltv_df["estimated_ltv"].median()
    top10 = ltv_df.head(10)[["customer_id", "churn_probability", "expected_remaining_months",
                               "historical_avg_monthly", "estimated_ltv"]]
    top10_str = top10.to_string(index=False)

    seg_tbl = ""
    if not seg_ltv.empty:
        def tbl(d: pd.DataFrame) -> str:
            head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
            rows = ["| " + " | ".join(f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row) + " |"
                    for row in d.itertuples(index=False)]
            return head + "\n".join(rows)
        seg_tbl = f"\n## LTV by customer segment\n\n{tbl(seg_ltv)}\n"

    text = f"""# Customer Lifetime Value estimation (Phase 2, enhancement 6)

_Generated by `python -m src.customer_ltv`; every number was computed from the data._

## Method

```
historical_avg_monthly  = total_charges / max(tenure_months, 1)
expected_remaining      = min((1 - churn_prob) / churn_prob, {MAX_REMAINING_MONTHS})
estimated_ltv           = historical_avg_monthly × expected_remaining
```

The expected remaining months formula comes from the geometric distribution: if a customer
has probability `p` of churning each period, the expected number of *additional* periods
before churning is `(1-p)/p`.  Near-zero `p` values are capped at {MAX_REMAINING_MONTHS} months (10 years).

## Summary

| Metric | Value |
|---|---|
| Customers | {len(ltv_df):,} |
| Total estimated LTV | ${total:,.0f} |
| Mean estimated LTV | ${mean:,.0f} |
| Median estimated LTV | ${median:,.0f} |
{seg_tbl}
## Top 10 customers by estimated LTV

```
{top10_str}
```

## Limitations

* The model gives a *one-period* churn probability, not a survival curve.  Applying it
  as a fixed per-period rate is a simplification; real churn hazard changes with tenure.
* No discount rate, acquisition cost, or future upsell revenue is modelled.
* Results are relative rankings useful for prioritising retention effort — they are
  not financial forecasts and should not be presented as such.
* Customers who have already churned (`churn_flag = 1`) are included in the data
  but receive high churn probabilities, so their estimated LTV is near zero.

![LTV distribution](figures/ltv_01_distribution.png)
"""
    (config.REPORTS_DIR / "ltv_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, _, y_train, _ = fe.split_data(X, y)

    models = mt.get_models(y_train)
    cv_results = mt.cross_validate_models(models, X_train, y_train)
    champion_name = mt.select_champion(cv_results)
    pipe = models[champion_name].fit(X_train, y_train)
    print(f"Champion: {champion_name}")

    ltv_df = estimate_ltv(df, pipe)

    # Join with segmentation if available
    seg_path = config.DASHBOARD_DATA_DIR / "customer_clusters.csv"
    seg_df = pd.read_csv(seg_path) if seg_path.exists() else pd.DataFrame()
    seg_ltv = ltv_by_segment(ltv_df, seg_df) if not seg_df.empty else pd.DataFrame()

    plot_ltv_distribution(ltv_df)
    write_report(ltv_df, seg_ltv)

    config.DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ltv_df.to_csv(config.DASHBOARD_DATA_DIR / "customer_ltv.csv", index=False)

    print(f"Mean LTV: ${ltv_df['estimated_ltv'].mean():,.0f}")
    print(f"Median LTV: ${ltv_df['estimated_ltv'].median():,.0f}")
    print(f"Saved {len(ltv_df)} rows → {config.DASHBOARD_DATA_DIR / 'customer_ltv.csv'}")
    print(f"Report → {config.REPORTS_DIR / 'ltv_results.md'}")


if __name__ == "__main__":
    main()
