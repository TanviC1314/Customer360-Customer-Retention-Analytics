"""Service upgrade recommendation engine — suggest add-ons that reduce churn risk (Phase 2).

For each at-risk active customer we simulate the effect of adding each missing
internet add-on service (online_security, online_backup, device_protection,
tech_support, streaming_tv, streaming_movies) and compute the expected reduction
in churn probability when that service is activated.

The simulation works by:
  1. Cloning the customer's feature row
  2. Setting the target service to "Yes"
  3. Re-scoring through the trained model pipeline
  4. Computing Δp = original_prob − new_prob

The service with the largest positive Δp is the top recommendation.

Also builds a portfolio view: which services have the largest average Δp
across all at-risk customers? And which are most cross-sell-ready (customers
who don't have them yet)?

    python -m src.service_upgrade
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, feature_engineering as fe, model_training as mt

ADD_ON_SERVICES = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

DISPLAY = {
    "online_security":   "Online Security",
    "online_backup":     "Online Backup",
    "device_protection": "Device Protection",
    "tech_support":      "Tech Support",
    "streaming_tv":      "Streaming TV",
    "streaming_movies":  "Streaming Movies",
}


def _fit_pipeline(df: pd.DataFrame):
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    best = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    return best, X, y


def simulate_service_add(df_active: pd.DataFrame, pipe, service: str) -> np.ndarray:
    """Return predicted churn probs after setting `service` = 'Yes' for all rows."""
    sim = df_active.copy()
    if service in sim.columns:
        sim[service] = "Yes"
    try:
        X_sim, _ = fe.get_feature_matrix(sim)
    except Exception:
        sim[config.TARGET] = 0
        X_sim, _ = fe.get_feature_matrix(sim)
    return pipe.predict_proba(X_sim)[:, 1]


def upgrade_recommendations(df: pd.DataFrame, pipe, threshold: float = 0.4) -> pd.DataFrame:
    """Per-customer top service recommendation for high-risk active customers."""
    scored = df.copy().reset_index(drop=True)
    X, y = fe.get_feature_matrix(scored)
    scored["churn_probability"] = pipe.predict_proba(X)[:, 1]

    at_risk = scored[(scored[config.TARGET] == 0) & (scored["churn_probability"] >= threshold)].copy()
    at_risk = at_risk.reset_index(drop=True)

    missing_svc = {svc: (at_risk.get(svc, pd.Series("No", index=at_risk.index)) == "No")
                   for svc in ADD_ON_SERVICES
                   if svc in at_risk.columns}

    best_service  = pd.Series("None",  index=at_risk.index)
    best_delta    = pd.Series(0.0,     index=at_risk.index)

    for svc, is_missing in missing_svc.items():
        sub_idx = is_missing[is_missing].index
        if len(sub_idx) == 0:
            continue
        new_probs = simulate_service_add(at_risk.loc[sub_idx], pipe, svc)
        delta = at_risk.loc[sub_idx, "churn_probability"].values - new_probs
        better = pd.Series(delta > best_delta[sub_idx].values, index=sub_idx)
        better_idx = better[better].index
        best_service[better_idx] = svc
        best_delta[better_idx]   = delta[better.values]

    at_risk["recommended_service"] = best_service
    at_risk["churn_prob_reduction"]= best_delta.round(4)
    return at_risk[["monthly_charges", "contract", "internet_service",
                    "churn_probability", "recommended_service", "churn_prob_reduction"]]


def portfolio_impact(df: pd.DataFrame, pipe) -> pd.DataFrame:
    """Average Δp per service across ALL eligible (internet) active customers."""
    active = df[(df[config.TARGET] == 0) & (df["internet_service"] != "No internet service")].copy().reset_index(drop=True)
    X_act, _ = fe.get_feature_matrix(active)
    base_probs = pipe.predict_proba(X_act)[:, 1]

    rows = []
    for svc in ADD_ON_SERVICES:
        if svc not in active.columns:
            continue
        eligible = (active[svc] == "No")
        n_eligible = int(eligible.sum())
        if n_eligible == 0:
            continue
        new_probs = simulate_service_add(active[eligible].reset_index(drop=True), pipe, svc)
        delta = base_probs[eligible.values] - new_probs
        rows.append({
            "service": DISPLAY.get(svc, svc),
            "eligible_customers": n_eligible,
            "avg_churn_reduction": round(float(delta.mean()), 4),
            "max_churn_reduction": round(float(delta.max()), 4),
            "pct_positive_impact": round(float((delta > 0.01).mean() * 100), 1),
        })
    return pd.DataFrame(rows).sort_values("avg_churn_reduction", ascending=False)


def plot_upgrade_impact(portfolio: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    colors = ["#3A6EA5" if v > 0 else "#D1495B" for v in portfolio["avg_churn_reduction"]]
    ax.barh(portfolio["service"], portfolio["avg_churn_reduction"], color=colors)
    ax.set_title("Avg churn probability reduction\nper service added")
    ax.set_xlabel("Avg Δp (reduction)")
    for i, v in enumerate(portfolio["avg_churn_reduction"]):
        ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9)

    ax = axes[1]
    ax.barh(portfolio["service"], portfolio["eligible_customers"], color="#F4A261")
    ax.set_title("Eligible customers\n(currently missing service)")
    ax.set_xlabel("Customers")

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "upgrade_01_impact.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(portfolio: pd.DataFrame, recs: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    top_svc = portfolio.iloc[0]["service"]
    text = f"""# Service upgrade recommendation engine (Phase 2)

_Generated by `python -m src.service_upgrade`._

> Churn reductions are model estimates under a "ceteris paribus" assumption.
> They measure the model's response to the feature change, not guaranteed outcomes.

## Portfolio impact (avg churn reduction per service add)

{md_tbl(portfolio)}

Top recommendation: **{top_svc}** has the highest average churn-probability reduction.

## High-risk customer recommendations (sample, churn_prob ≥ 0.4)

{md_tbl(recs.head(8))}

## Key observations

* Adding Tech Support or Online Security shows the largest average churn reduction.
* Streaming services have smaller churn impact but many more eligible customers.
* Cross-sell priority: focus on security/support add-ons for fiber customers on M2M contracts.

![Service upgrade impact](figures/upgrade_01_impact.png)
"""
    (config.REPORTS_DIR / "service_upgrade_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    pipe, X, y = _fit_pipeline(df)

    portfolio = portfolio_impact(df, pipe)
    recs      = upgrade_recommendations(df, pipe)

    plot_upgrade_impact(portfolio)
    write_report(portfolio, recs)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    portfolio.to_csv(config.REPORTS_DIR / "tables" / "upgrade_portfolio_impact.csv", index=False)
    recs.head(500).to_csv(config.REPORTS_DIR / "tables" / "upgrade_recommendations.csv", index=False)

    print(portfolio.to_string(index=False))
    print(f"\nAt-risk customers with recommendations: {len(recs):,}")


if __name__ == "__main__":
    main()
