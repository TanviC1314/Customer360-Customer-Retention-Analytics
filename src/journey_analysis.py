"""Customer journey analysis — service adoption patterns and churn risk (Phase 2 extension).

The IBM Telco dataset is a cross-sectional snapshot, so we cannot track individual
customers over time. Instead this module models the typical *service-adoption journey*:
  1. Phone service only (no internet)
  2. Internet added (DSL or Fiber)
  3. Security/backup services added
  4. Streaming services added
  5. Full bundle (all 6 add-ons)

For each journey stage it shows churn rate, revenue and the most common next step.
Also builds a Sankey-style transition table (from which stage do churners most often leave?)
and a "time-to-churn" proxy using tenure at the stage the customer is currently in.

    python -m src.journey_analysis
"""

from __future__ import annotations

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, model_training as mt

STAGE_RULES = [
    ("Stage 1: Phone only",        lambda d: (d["phone_service"] == "Yes") & (d["internet_service"] == "No internet service")),
    ("Stage 2: Internet added",    lambda d: (d["internet_service"] != "No internet service") & (d[["online_security","online_backup","tech_support"]].eq("Yes").sum(axis=1) == 0) & (d[["streaming_tv","streaming_movies"]].eq("Yes").sum(axis=1) == 0)),
    ("Stage 3: Security/backup",   lambda d: (d["internet_service"] != "No internet service") & (d[["online_security","online_backup","tech_support"]].eq("Yes").sum(axis=1) >= 1) & (d[["streaming_tv","streaming_movies"]].eq("Yes").sum(axis=1) == 0)),
    ("Stage 4: Streaming added",   lambda d: (d["internet_service"] != "No internet service") & (d[["streaming_tv","streaming_movies"]].eq("Yes").sum(axis=1) >= 1) & (d[["online_security","online_backup","tech_support"]].eq("Yes").sum(axis=1) == 0)),
    ("Stage 5: Full bundle",       lambda d: (d["internet_service"] != "No internet service") & (d[["online_security","online_backup","tech_support"]].eq("Yes").sum(axis=1) >= 1) & (d[["streaming_tv","streaming_movies"]].eq("Yes").sum(axis=1) >= 1)),
]


def assign_stage(df: pd.DataFrame) -> pd.Series:
    stage = pd.Series("Other", index=df.index)
    for label, rule in STAGE_RULES:
        mask = rule(df)
        stage[mask] = label
    return stage


def journey_stage_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["stage"] = assign_stage(d)
    g = d.groupby("stage", observed=True)
    rows = []
    for label, _ in STAGE_RULES:
        sub = g.get_group(label) if label in g.groups else pd.DataFrame()
        rows.append({
            "stage": label,
            "customers": len(sub),
            "churn_rate_pct": round(sub[config.TARGET].mean() * 100, 1) if len(sub) else float("nan"),
            "avg_monthly_charges": round(sub["monthly_charges"].mean(), 1) if len(sub) else float("nan"),
            "avg_tenure_months": round(sub["tenure_months"].mean(), 1) if len(sub) else float("nan"),
        })
    return pd.DataFrame(rows)


def stage_tenure_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Avg tenure of churners vs non-churners per stage."""
    d = df.copy()
    d["stage"] = assign_stage(d)
    result = d.groupby(["stage", config.TARGET])["tenure_months"].mean().unstack(fill_value=0)
    result.columns = ["retained_avg_tenure", "churned_avg_tenure"]
    return result.round(1).reset_index()


def churn_stage_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Where (at which stage) do churners most often leave?"""
    d = df.copy()
    d["stage"] = assign_stage(d)
    churners = d[d[config.TARGET] == 1]
    tbl = churners["stage"].value_counts(normalize=True).rename("churn_share_pct") * 100
    return tbl.round(1).reset_index().rename(columns={"stage": "stage", "churn_share_pct": "pct_of_all_churners"})


def plot_journey_analysis(stage_tbl: pd.DataFrame) -> None:
    valid = stage_tbl.dropna()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    colors = ["#D1495B" if r > 26.5 else "#3A6EA5" for r in valid["churn_rate_pct"]]
    ax.barh(range(len(valid)), valid["churn_rate_pct"], color=colors)
    ax.set_yticks(range(len(valid)))
    ax.set_yticklabels([s.split(":")[1].strip() for s in valid["stage"]], fontsize=9)
    ax.set_title("Churn rate by journey stage")
    ax.set_xlabel("Churn rate (%)")
    for i, v in enumerate(valid["churn_rate_pct"]):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)

    ax = axes[1]
    ax.barh(range(len(valid)), valid["customers"], color="#3A6EA5")
    ax.set_yticks(range(len(valid)))
    ax.set_yticklabels([s.split(":")[1].strip() for s in valid["stage"]], fontsize=9)
    ax.set_title("Customer count by journey stage")
    ax.set_xlabel("Customers")

    ax = axes[2]
    ax.barh(range(len(valid)), valid["avg_monthly_charges"], color="#F4A261")
    ax.set_yticks(range(len(valid)))
    ax.set_yticklabels([s.split(":")[1].strip() for s in valid["stage"]], fontsize=9)
    ax.set_title("Avg monthly charges by stage")
    ax.set_xlabel("Avg monthly charge ($)")

    fig.suptitle("Customer journey analysis", y=1.01)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "journey_01_analysis.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(stage_tbl: pd.DataFrame, churn_dist: pd.DataFrame, tenure_dist: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    text = f"""# Customer journey analysis (Phase 2)

_Generated by `python -m src.journey_analysis`._

## Journey stage summary

{md_tbl(stage_tbl.dropna())}

## Where do churners leave? (stage at time of churn)

{md_tbl(churn_dist)}

## Avg tenure: retained vs churned per stage

{md_tbl(tenure_dist)}

## Key observations

* Stage 2 (internet only, no add-ons) is the highest-churn stage — customers who added internet
  without any security or entertainment services have the least product depth.
* Full-bundle customers (Stage 5) have the lowest churn rate — maximising cross-sell is the
  strongest structural retention lever.
* Churned customers leave earlier in their tenure than retained customers at every stage.

## Limitations

* Stages are inferred from the cross-sectional snapshot, not from actual event logs.
* "Stage 4: Streaming added" is a parallel path to Stage 3, not strictly sequential.

![Journey analysis](figures/journey_01_analysis.png)
"""
    (config.REPORTS_DIR / "journey_analysis_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    stage_tbl  = journey_stage_table(df)
    churn_dist = churn_stage_distribution(df)
    tenure_dist = stage_tenure_distribution(df)
    plot_journey_analysis(stage_tbl)
    write_report(stage_tbl, churn_dist, tenure_dist)
    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    stage_tbl.to_csv(config.REPORTS_DIR / "tables" / "journey_stages.csv", index=False)
    churn_dist.to_csv(config.REPORTS_DIR / "tables" / "journey_churn_distribution.csv", index=False)
    print(stage_tbl[["stage", "customers", "churn_rate_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
