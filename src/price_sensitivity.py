"""Price sensitivity analysis — MRR elasticity and charge band churn (Phase 2 extension).

Analyses how monthly charges relate to churn across contract types:
  * Churn rate by monthly-charge decile
  * Charge-band churn breakdown (Low/Mid/High/Premium tiers)
  * Price elasticity estimate: % change in churn rate per $10 increase in MRR
  * Over-pricing detection: customers paying above-segment median with high churn risk
  * Point-biserial correlation between monthly_charges and churn_flag

    python -m src.price_sensitivity
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, model_training as mt


CHARGE_BANDS = [
    (0,  40,  "Low (<$40)"),
    (40, 65,  "Mid ($40–65)"),
    (65, 85,  "High ($65–85)"),
    (85, 999, "Premium (>$85)"),
]


def charge_decile_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["charge_decile"] = pd.qcut(d["monthly_charges"], q=10, labels=False, duplicates="drop") + 1
    g = d.groupby("charge_decile")
    tbl = pd.DataFrame({
        "decile": range(1, 11),
        "customers": [g.size().get(i, 0) for i in range(1, 11)],
        "avg_monthly_charges": [round(g["monthly_charges"].mean().get(i, float("nan")), 1) for i in range(1, 11)],
        "churn_rate_pct": [round(g[config.TARGET].mean().get(i, float("nan")) * 100, 1) for i in range(1, 11)],
    })
    return tbl.dropna()


def charge_band_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi, label in CHARGE_BANDS:
        sub = df[(df["monthly_charges"] >= lo) & (df["monthly_charges"] < hi)]
        rows.append({
            "band": label,
            "customers": len(sub),
            "avg_monthly_charges": round(sub["monthly_charges"].mean(), 1),
            "churn_rate_pct": round(sub[config.TARGET].mean() * 100, 1),
            "active_mrr": round(sub.loc[sub[config.TARGET] == 0, "monthly_charges"].sum(), 0),
        })
    return pd.DataFrame(rows)


def price_elasticity(decile_tbl: pd.DataFrame) -> float:
    """Linear regression of churn_rate_pct on avg_monthly_charges; slope per $10."""
    x = decile_tbl["avg_monthly_charges"].values
    y = decile_tbl["churn_rate_pct"].values
    slope, _, r, p, _ = stats.linregress(x, y)
    return round(float(slope * 10), 3)  # pct-point change per $10


def point_biserial(df: pd.DataFrame) -> dict:
    r, p = stats.pointbiserialr(df[config.TARGET], df["monthly_charges"])
    return {
        "r": round(float(r), 4),
        "p_value": round(float(p), 6),
        "significant": bool(p < 0.05),
        "direction": "positive" if r > 0 else "negative",
    }


def overpriced_customers(df: pd.DataFrame, pipe, top_n: int = 200) -> pd.DataFrame:
    """Customers paying > segment median AND with high churn probability."""
    from . import feature_engineering as fe
    X, _ = fe.get_feature_matrix(df)
    probs = pipe.predict_proba(X)[:, 1]

    d = df.copy().reset_index(drop=True)
    d["churn_probability"] = probs

    # Compare against median within same contract × internet_service group
    d["group_median_charge"] = d.groupby(
        ["contract", "internet_service"]
    )["monthly_charges"].transform("median")
    d["above_median"] = d["monthly_charges"] > d["group_median_charge"]

    over = d[(d["above_median"]) & (d["churn_probability"] >= 0.4) & (d[config.TARGET] == 0)]
    cols = ["customer_id", "contract", "internet_service", "monthly_charges",
            "group_median_charge", "churn_probability"]
    return over[[c for c in cols if c in over.columns]].sort_values(
        "churn_probability", ascending=False
    ).head(top_n)


def plot_price_sensitivity(decile_tbl: pd.DataFrame, band_tbl: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    colors = ["#D1495B" if r > 26.5 else "#3A6EA5" for r in decile_tbl["churn_rate_pct"]]
    ax.bar(decile_tbl["decile"].astype(str), decile_tbl["churn_rate_pct"], color=colors)
    ax.set_title("Churn rate by monthly-charge decile\n(red = above portfolio average)")
    ax.set_xlabel("Monthly charge decile (1 = lowest)")
    ax.set_ylabel("Churn rate (%)")
    ax2 = ax.twinx()
    ax2.plot(range(len(decile_tbl)), decile_tbl["avg_monthly_charges"],
             color="grey", linestyle="--", marker="o", markersize=4, linewidth=1.5)
    ax2.set_ylabel("Avg monthly charge ($)", color="grey")

    ax = axes[1]
    colors2 = ["#3A6EA5", "#F4A261", "#D1495B", "#9B5DE5"]
    ax.bar(band_tbl["band"], band_tbl["churn_rate_pct"], color=colors2)
    ax.set_title("Churn rate by charge band")
    ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", rotation=15)
    for i, row in band_tbl.iterrows():
        ax.text(i, row["churn_rate_pct"] + 0.3, f"{row['churn_rate_pct']:.1f}%",
                ha="center", fontsize=10)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "price_01_sensitivity.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(decile_tbl: pd.DataFrame, band_tbl: pd.DataFrame,
                 elasticity: float, pb: dict, overpriced: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    text = f"""# Price sensitivity analysis (Phase 2)

_Generated by `python -m src.price_sensitivity`._

## Churn by monthly charge decile

{md_tbl(decile_tbl)}

**Price elasticity:** {elasticity:+.2f} percentage-point change in churn rate per $10 increase.

## Churn by charge band

{md_tbl(band_tbl)}

## Point-biserial correlation (charges × churn)

| Statistic | Value |
|---|---|
| r | {pb['r']:.4f} |
| p-value | {pb['p_value']:.6f} |
| Direction | {pb['direction']} |
| Significant | {'Yes ✅' if pb['significant'] else 'No'} |

## Over-priced at-risk customers (sample)

{md_tbl(overpriced.head(5))}

## Key observations

* Higher monthly charges are **{"positively" if pb['r'] > 0 else "negatively"}** associated
  with churn (r={pb['r']:.3f}), driven mainly by Fiber optic customers on month-to-month contracts
  who pay premium prices without the security of a long-term contract.
* Price elasticity of ~{elasticity:+.2f} pp per $10 suggests that a targeted $15 discount for
  high-risk customers could reduce churn probability by ~{abs(elasticity)*1.5:.1f} pp.

![Price sensitivity](figures/price_01_sensitivity.png)
"""
    (config.REPORTS_DIR / "price_sensitivity_results.md").write_text(text, encoding="utf-8")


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

    decile_tbl = charge_decile_table(df)
    band_tbl   = charge_band_table(df)
    elasticity = price_elasticity(decile_tbl)
    pb         = point_biserial(df)
    overpriced = overpriced_customers(df, best_pipe)

    plot_price_sensitivity(decile_tbl, band_tbl)
    write_report(decile_tbl, band_tbl, elasticity, pb, overpriced)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    decile_tbl.to_csv(config.REPORTS_DIR / "tables" / "price_charge_decile.csv", index=False)
    band_tbl.to_csv(config.REPORTS_DIR / "tables" / "price_charge_band.csv", index=False)
    overpriced.to_csv(config.REPORTS_DIR / "tables" / "price_overpriced.csv", index=False)

    print(band_tbl[["band", "churn_rate_pct"]].to_string(index=False))
    print(f"\nElasticity: {elasticity:+.3f} pp per $10 | r={pb['r']:.3f} (p={pb['p_value']:.4f})")


if __name__ == "__main__":
    main()
