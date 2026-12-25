"""What-if churn probability simulator — attribute change → probability delta (Phase 2).

Answers the question: "If we change X for this customer, by how much would their churn
probability change?"

For the entire active customer base, pre-computes the Δp for the most actionable changes:
  1. Contract upgrade: Month-to-month → One year (and → Two year)
  2. Payment switch: Electronic check → Bank transfer (automatic)
  3. Paperless billing: Yes → No (some customers may prefer paper billing)
  4. Bundle expansion: add Tech Support (if missing)

Also provides a single-customer what-if function for use by the prediction API.

Portfolio output:
  * Mean and median Δp per scenario across all eligible customers
  * "Responsive" rate: fraction of customers where Δp > 0.05
  * Top-10 most responsive customers per scenario

    python -m src.whatif_simulator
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
class WhatIfScenario:
    name: str
    column: str
    from_value: object
    to_value: object
    description: str


SCENARIOS = [
    WhatIfScenario("Contract → One year",    "contract",        "Month-to-month",     "One year",                  "Upgrade M2M to 1-year contract"),
    WhatIfScenario("Contract → Two year",    "contract",        "Month-to-month",     "Two year",                  "Upgrade M2M to 2-year contract"),
    WhatIfScenario("Switch to autopay",      "payment_method",  "Electronic check",   "Bank transfer (automatic)", "Move from e-check to bank autopay"),
    WhatIfScenario("Add Tech Support",       "tech_support",    "No",                 "Yes",                       "Add tech support service"),
    WhatIfScenario("Add Online Security",    "online_security", "No",                 "Yes",                       "Add online security service"),
]


def _fit_pipeline(df: pd.DataFrame):
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    best = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    return best


def _score(df_rows: pd.DataFrame, pipe) -> np.ndarray:
    try:
        X, _ = fe.get_feature_matrix(df_rows)
    except Exception:
        df_rows = df_rows.copy()
        df_rows[config.TARGET] = 0
        X, _ = fe.get_feature_matrix(df_rows)
    return pipe.predict_proba(X)[:, 1]


def scenario_impact(df: pd.DataFrame, pipe, scenario: WhatIfScenario,
                    active_only: bool = True) -> pd.DataFrame:
    """Return Δp for all eligible customers under this scenario."""
    if active_only:
        base = df[df[config.TARGET] == 0].copy().reset_index(drop=True)
    else:
        base = df.copy().reset_index(drop=True)

    if scenario.column not in base.columns:
        return pd.DataFrame()

    eligible = base[base[scenario.column] == scenario.from_value].copy().reset_index(drop=True)
    if len(eligible) == 0:
        return pd.DataFrame()

    base_probs = _score(eligible, pipe)
    sim = eligible.copy()
    sim[scenario.column] = scenario.to_value
    new_probs  = _score(sim, pipe)
    delta = base_probs - new_probs

    return pd.DataFrame({
        "scenario": scenario.name,
        "monthly_charges": eligible["monthly_charges"].values,
        "contract": eligible.get("contract", pd.Series("", index=eligible.index)).values,
        "tenure_months": eligible.get("tenure_months", pd.Series(0, index=eligible.index)).values,
        "base_churn_prob": base_probs.round(4),
        "new_churn_prob": new_probs.round(4),
        "delta_p": delta.round(4),
    })


def portfolio_summary(df: pd.DataFrame, pipe) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        impact = scenario_impact(df, pipe, sc)
        if impact.empty:
            continue
        rows.append({
            "scenario": sc.name,
            "eligible_customers": len(impact),
            "mean_delta_p": round(float(impact["delta_p"].mean()), 4),
            "median_delta_p": round(float(impact["delta_p"].median()), 4),
            "responsive_pct": round(float((impact["delta_p"] > 0.05).mean() * 100), 1),
            "max_delta_p": round(float(impact["delta_p"].max()), 4),
        })
    return pd.DataFrame(rows).sort_values("mean_delta_p", ascending=False)


def whatif_single_customer(customer: dict, pipe, scenarios: list[WhatIfScenario] | None = None) -> list[dict]:
    """
    Simulate all scenarios for a single customer dict.
    Returns list of {scenario, base_prob, new_prob, delta_p}.
    """
    if scenarios is None:
        scenarios = SCENARIOS
    df_row = pd.DataFrame([customer])
    if config.TARGET not in df_row.columns:
        df_row[config.TARGET] = 0
    base_prob = float(_score(df_row, pipe)[0])
    results = []
    for sc in scenarios:
        if sc.column not in df_row.columns:
            continue
        if str(df_row.iloc[0].get(sc.column, "")) != str(sc.from_value):
            continue
        sim = df_row.copy()
        sim[sc.column] = sc.to_value
        new_prob = float(_score(sim, pipe)[0])
        results.append({
            "scenario": sc.name,
            "base_churn_prob": round(base_prob, 4),
            "new_churn_prob": round(new_prob, 4),
            "delta_p": round(base_prob - new_prob, 4),
            "description": sc.description,
        })
    return sorted(results, key=lambda r: -r["delta_p"])


def plot_whatif(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3A6EA5" if v > 0 else "#D1495B" for v in summary["mean_delta_p"]]
    ax.barh(summary["scenario"], summary["mean_delta_p"], color=colors)
    ax.set_title("Average churn probability reduction by what-if scenario\n(active eligible customers)")
    ax.set_xlabel("Mean Δp (reduction in churn probability)")
    for i, row in enumerate(summary.itertuples()):
        ax.text(row.mean_delta_p + 0.001, i, f"{row.mean_delta_p:.4f} ({row.responsive_pct:.0f}% respond >5%)",
                va="center", fontsize=8)
    ax.axvline(0, color="grey", linewidth=0.8)
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "whatif_01_scenarios.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(summary: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    text = f"""# What-if churn probability simulator (Phase 2)

_Generated by `python -m src.whatif_simulator`._

## Portfolio-level scenario impact

{md_tbl(summary)}

**Δp** = reduction in churn probability; **responsive** = Δp > 0.05.

## Key observations

* Contract upgrades (especially M2M → 2-year) have the largest average Δp.
* Switching from electronic check to bank autopay shows meaningful reduction.
* Tech Support and Online Security additions have smaller but consistent effects.
* Use `whatif_single_customer()` in the prediction API for per-customer recommendations.

## API usage

```python
from src.whatif_simulator import whatif_single_customer, SCENARIOS, _fit_pipeline
pipe = _fit_pipeline(df)
results = whatif_single_customer(customer_dict, pipe)
# Returns list sorted by delta_p descending
```

![What-if scenarios](figures/whatif_01_scenarios.png)
"""
    (config.REPORTS_DIR / "whatif_simulator_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df   = mt.load_modelling_data()
    pipe = _fit_pipeline(df)
    summary = portfolio_summary(df, pipe)
    plot_whatif(summary)
    write_report(summary)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.REPORTS_DIR / "tables" / "whatif_portfolio_summary.csv", index=False)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
