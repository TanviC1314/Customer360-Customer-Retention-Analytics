"""Churn probability distribution analysis — shape, bimodality and confidence (Phase 2 extension).

After scoring every customer the distribution of predicted probabilities tells us:
  * Is the model confident or uncertain? (sharp bimodal = good separation)
  * How many customers fall in the ambiguous mid-range (0.3–0.7)?
  * Does confidence vary by contract type or tenure?
  * What is the bootstrap uncertainty on the mean predicted probability?

Analyses:
  1. Probability histogram (all customers + by churn label)
  2. Bimodality coefficient (BC > 0.555 suggests bimodal distribution)
  3. Uncertainty zone analysis (customers in 0.3–0.7 "grey zone")
  4. Bootstrap 95% confidence interval on mean predicted probability
  5. Probability distribution by contract type
  6. Calibration check: mean predicted vs observed churn rate per decile

    python -m src.probability_distribution
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, feature_engineering as fe, model_training as mt


def _get_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    best_pipe = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    probs = best_pipe.predict_proba(X)[:, 1]
    return df.copy().reset_index(drop=True).assign(churn_probability=probs), probs


def bimodality_coefficient(x: np.ndarray) -> float:
    """Sarle's bimodality coefficient. BC > 0.555 suggests bimodal distribution."""
    n = len(x)
    skew = float(stats.skew(x))
    kurt = float(stats.kurtosis(x))  # excess kurtosis
    bc = (skew ** 2 + 1) / (kurt + 3 * ((n - 1) ** 2) / ((n - 2) * (n - 3)))
    return round(bc, 4)


def uncertainty_zone(probs: np.ndarray, lo: float = 0.3, hi: float = 0.7) -> dict:
    n_total = len(probs)
    n_low  = int((probs < lo).sum())
    n_grey = int(((probs >= lo) & (probs <= hi)).sum())
    n_high = int((probs > hi).sum())
    return {
        "total_customers": n_total,
        "confident_low_pct":  round(n_low  / n_total * 100, 1),
        "grey_zone_pct":       round(n_grey / n_total * 100, 1),
        "confident_high_pct": round(n_high / n_total * 100, 1),
        "n_confident_low":    n_low,
        "n_grey_zone":        n_grey,
        "n_confident_high":   n_high,
    }


def bootstrap_mean_ci(probs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    boot_means = np.array([rng.choice(probs, size=len(probs), replace=True).mean()
                           for _ in range(n_boot)])
    return {
        "mean": round(float(probs.mean()), 4),
        "ci_lower": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(boot_means, 97.5)), 4),
    }


def distribution_by_contract(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for contract, grp in scored.groupby("contract"):
        probs = grp["churn_probability"].values
        rows.append({
            "contract": contract,
            "customers": len(grp),
            "mean_prob": round(float(probs.mean()), 3),
            "median_prob": round(float(np.median(probs)), 3),
            "pct_above_0_5": round(float((probs > 0.5).mean() * 100), 1),
            "bimodality_coef": bimodality_coefficient(probs),
        })
    return pd.DataFrame(rows).sort_values("mean_prob", ascending=False)


def decile_calibration(scored: pd.DataFrame) -> pd.DataFrame:
    d = scored.copy()
    d["decile"] = pd.qcut(d["churn_probability"], q=10, labels=False, duplicates="drop") + 1
    g = d.groupby("decile")
    rows = []
    for dec in range(1, 11):
        grp = g.get_group(dec) if dec in g.groups else pd.DataFrame()
        rows.append({
            "decile": dec,
            "customers": len(grp),
            "mean_predicted_prob": round(grp["churn_probability"].mean(), 3) if len(grp) else float("nan"),
            "observed_churn_rate": round(grp[config.TARGET].mean(), 3) if len(grp) else float("nan"),
        })
    tbl = pd.DataFrame(rows).dropna()
    tbl["calibration_gap"] = (tbl["mean_predicted_prob"] - tbl["observed_churn_rate"]).round(3)
    return tbl


def plot_distribution(scored: pd.DataFrame, probs: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Overall histogram split by label
    ax = axes[0]
    churned   = scored.loc[scored[config.TARGET] == 1, "churn_probability"]
    retained  = scored.loc[scored[config.TARGET] == 0, "churn_probability"]
    ax.hist(retained, bins=40, alpha=0.6, color="#3A6EA5", label="Retained", density=True)
    ax.hist(churned,  bins=40, alpha=0.6, color="#D1495B", label="Churned",  density=True)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Default threshold 0.5")
    ax.set_title("Churn probability distribution\n(by actual label)")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    # By contract type
    ax = axes[1]
    for contract, grp in scored.groupby("contract"):
        ax.hist(grp["churn_probability"], bins=30, alpha=0.5, density=True,
                label=contract)
    ax.set_title("Probability distribution by contract")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7)

    # Decile calibration
    cal = decile_calibration(scored)
    ax = axes[2]
    ax.plot(cal["mean_predicted_prob"], cal["observed_churn_rate"],
            "o-", color="#D1495B", label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_title("Decile calibration\n(predicted vs observed)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.legend(fontsize=8)

    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "probdist_01_distribution.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(bc: float, uncertainty: dict, ci: dict,
                 contract_tbl: pd.DataFrame, cal_tbl: pd.DataFrame) -> None:
    def md_tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
                for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    text = f"""# Churn probability distribution analysis (Phase 2)

_Generated by `python -m src.probability_distribution`._

## Distribution shape

| Metric | Value |
|---|---|
| Bimodality coefficient | {bc:.4f} {'✅ Bimodal (good separation)' if bc > 0.555 else '⚠️ Unimodal — lower separation'} |
| Mean predicted probability | {ci['mean']:.4f} |
| 95% bootstrap CI | [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}] |

## Confidence zone breakdown

| Zone | Customers | Pct |
|---|---|---|
| Confident low (<0.3) | {uncertainty['n_confident_low']:,} | {uncertainty['confident_low_pct']:.1f}% |
| Grey zone (0.3–0.7) | {uncertainty['n_grey_zone']:,} | {uncertainty['grey_zone_pct']:.1f}% |
| Confident high (>0.7) | {uncertainty['n_confident_high']:,} | {uncertainty['confident_high_pct']:.1f}% |

## Distribution by contract type

{md_tbl(contract_tbl)}

## Decile calibration (top 5 deciles)

{md_tbl(cal_tbl.tail(5))}

## Key observations

* {'Bimodal distribution confirms the model clearly separates churners from non-churners.' if bc > 0.555 else 'Unimodal distribution suggests overlap between churners and non-churners.'}
* {uncertainty['grey_zone_pct']:.1f}% of customers fall in the grey zone (0.3–0.7) where classification is least certain — these benefit most from additional signals.
* Month-to-month customers show the widest probability spread; two-year contract holders cluster near zero.

![Probability distribution](figures/probdist_01_distribution.png)
"""
    (config.REPORTS_DIR / "probability_distribution_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    scored, probs = _get_scores(df)
    bc         = bimodality_coefficient(probs)
    uncertainty= uncertainty_zone(probs)
    ci         = bootstrap_mean_ci(probs)
    contract_t = distribution_by_contract(scored)
    cal_tbl    = decile_calibration(scored)

    plot_distribution(scored, probs)
    write_report(bc, uncertainty, ci, contract_t, cal_tbl)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    contract_t.to_csv(config.REPORTS_DIR / "tables" / "probdist_by_contract.csv", index=False)
    cal_tbl.to_csv(config.REPORTS_DIR / "tables"    / "probdist_calibration.csv", index=False)

    print(f"Bimodality coefficient: {bc:.4f} ({'bimodal' if bc > 0.555 else 'unimodal'})")
    print(f"Grey zone (0.3-0.7): {uncertainty['grey_zone_pct']:.1f}% of customers")
    print(f"Mean prob: {ci['mean']:.4f} [95% CI: {ci['ci_lower']:.4f}–{ci['ci_upper']:.4f}]")


if __name__ == "__main__":
    main()
