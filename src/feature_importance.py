"""Multi-method feature importance comparison (Phase 2, enhancement 3).

Compares three importance measures side-by-side so over-reliance on any one method
is avoided:
  1. Permutation importance on the held-out test set (model-agnostic, unbiased).
  2. Logistic Regression odds ratios (coefficient magnitude after scaling).
  3. Mean |SHAP| from the XGBoost champion (from explainability.py).

    python -m src.feature_importance
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config, feature_engineering as fe, model_training as mt
from .explainability import (
    _get_preprocessor_and_model,
    _encoded_feature_names,
    _ohe_to_original_mapping,
    aggregate_to_original,
    compute_shap_values,
    global_importance,
)


# --------------------------------------------------------------------------- #
# Permutation importance
# --------------------------------------------------------------------------- #

def permutation_importance_df(
    pipe,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Permutation importance on the test set.

    sklearn's ``permutation_importance`` is called on the full pipeline with the
    *original* (pre-encoded) feature matrix, so each original column is permuted
    as a whole unit.  This avoids the index-mismatch that would arise from trying
    to map encoded-space importances back to originals.
    """
    result = permutation_importance(
        pipe, X_test, y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=-1,
    )
    # X_test columns are the original feature names
    rows = [
        {"feature": col, "permutation_importance": float(result.importances_mean[i])}
        for i, col in enumerate(X_test.columns)
    ]
    df = pd.DataFrame(rows).sort_values("permutation_importance", ascending=False).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Logistic Regression odds ratios
# --------------------------------------------------------------------------- #

def lr_odds_ratios(
    pipe,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Fit a Logistic Regression, return |log-odds| per original feature."""
    models = mt.get_models(y_train)
    lr_pipe = models["Logistic Regression"].fit(X_train, y_train)
    preprocessor, model = _get_preprocessor_and_model(lr_pipe)
    enc_names = _encoded_feature_names(preprocessor)
    mapping = _ohe_to_original_mapping(preprocessor, enc_names)

    coefs = model.coef_[0]
    orig_coef: dict[str, float] = {}
    for enc_col, orig_col in mapping.items():
        try:
            idx = enc_names.index(enc_col)
        except ValueError:
            continue
        orig_coef[orig_col] = orig_coef.get(orig_col, 0.0) + abs(coefs[idx])

    df = pd.DataFrame(list(orig_coef.items()), columns=["feature", "lr_abs_log_odds"])
    return df.sort_values("lr_abs_log_odds", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Combined table
# --------------------------------------------------------------------------- #

def combined_table(
    perm: pd.DataFrame,
    shap: pd.DataFrame,
    lr: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all three measures; rank each 1 = most important."""
    df = perm.set_index("feature").join(
        shap.set_index("feature"), how="outer"
    ).join(
        lr.set_index("feature"), how="outer"
    ).fillna(0).reset_index()
    df = df.rename(columns={"index": "feature", "mean_abs_shap": "shap_importance"})

    for col in ("permutation_importance", "shap_importance", "lr_abs_log_odds"):
        rank_col = col.replace("importance", "rank").replace("abs_log_odds", "rank")
        df[f"{col.split('_')[0]}_rank"] = df[col].rank(ascending=False, method="min").astype(int)

    # Average rank (lower = more consistently important across methods)
    df["avg_rank"] = (df["permutation_rank"] + df["shap_rank"] + df["lr_rank"]) / 3
    return df.sort_values("avg_rank").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #

def plot_comparison(combined: pd.DataFrame, top_n: int = 15) -> None:
    top = combined.head(top_n)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    colors = ["#3A6EA5", "#D1495B", "#5FAD56"]
    cols_labels = [
        ("permutation_importance", "Permutation importance\n(test-set ROC-AUC drop)"),
        ("shap_importance", "Mean |SHAP value|\n(XGBoost, log-odds)"),
        ("lr_abs_log_odds", "LR |log-odds|\n(coefficient magnitude)"),
    ]
    for ax, (col, title), color in zip(axes, cols_labels, colors):
        vals = top[col][::-1]
        labels = top["feature"][::-1]
        ax.barh(labels, vals, color=color)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("")
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, vals.max() * 1.3)
    fig.suptitle(f"Feature importance — three methods compared (top {top_n})", fontweight="bold")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "fi_01_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def write_report(combined: pd.DataFrame, top_n: int = 15) -> None:
    top = combined.head(top_n)
    view = top[["feature", "permutation_rank", "shap_rank", "lr_rank", "avg_rank"]].copy()
    view["avg_rank"] = view["avg_rank"].round(1)
    view.columns = ["Feature", "Permutation rank", "SHAP rank", "LR rank", "Avg rank"]

    def tbl(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
        rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
        return head + "\n".join(rows)

    top1 = combined.iloc[0]["feature"]
    top1_avg = combined.iloc[0]["avg_rank"]
    text = f"""# Feature importance — multi-method comparison (Phase 2, enhancement 3)

_Generated by `python -m src.feature_importance`; every number was computed from the data._

## Methods

| Method | What it measures | Scope |
|---|---|---|
| Permutation importance | Drop in test-set ROC-AUC when a feature is randomly shuffled | Model-agnostic, evaluated on the held-out test set (no leakage) |
| Mean \\|SHAP value\\| | Average magnitude of the XGBoost SHAP contributions | XGBoost-specific, computed on 2,000 sampled customers |
| LR \\|log-odds\\| | Absolute logistic-regression coefficient after standard scaling | Linear proxy; reveals what a simpler model relies on |

OHE sub-columns are aggregated back to the original feature name for all three methods.

## Results (top {top_n} by average rank)

{tbl(view)}

**Most consistently important feature:** `{top1}` (average rank {top1_avg:.1f} across all three methods).

## Interpretation

* Agreement across methods increases confidence that a feature is genuinely influential, not an artefact of the model's assumptions.
* Disagreement is informative: a feature that ranks highly for LR but not SHAP may capture a linear signal that XGBoost spreads across correlated features.
* Permutation importance can understate correlated features (shuffling one leaves a correlated one intact); SHAP distributes credit more evenly.

## Limitations

* Permutation importance is computed on one fixed test split; re-splitting would give slightly different values.
* LR operates on the same pre-processed features but is a different model: its coefficient magnitudes are not directly comparable to SHAP values.
* Aggregating OHE sub-columns by summing (not mean) inflates the apparent importance of high-cardinality categorical features.

![Feature importance comparison](figures/fi_01_comparison.png)
"""
    (config.REPORTS_DIR / "feature_importance_results.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)

    models = mt.get_models(y_train)
    cv_results = mt.cross_validate_models(models, X_train, y_train)
    champion_name = mt.select_champion(cv_results)
    xgb_pipe = models[champion_name].fit(X_train, y_train)
    print(f"Champion: {champion_name}")

    print("Computing permutation importance…")
    perm = permutation_importance_df(xgb_pipe, X_test, y_test)

    print("Computing SHAP importance…")
    shap_vals, _, enc_names = compute_shap_values(xgb_pipe, X, sample_size=2000)
    preprocessor, _ = _get_preprocessor_and_model(xgb_pipe)
    mapping = _ohe_to_original_mapping(preprocessor, enc_names)
    shap_agg = aggregate_to_original(shap_vals, enc_names, mapping)
    shap_imp = global_importance(shap_agg)

    print("Computing LR odds ratios…")
    lr = lr_odds_ratios(None, X_train, y_train)

    combined = combined_table(perm, shap_imp, lr)
    plot_comparison(combined)
    write_report(combined)

    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    combined.round(4).to_csv(config.REPORTS_DIR / "tables" / "feature_importance_combined.csv", index=False)

    print(combined[["feature", "permutation_rank", "shap_rank", "lr_rank", "avg_rank"]].head(15).to_string(index=False))
    print(f"\nReport → {config.REPORTS_DIR / 'feature_importance_results.md'}")


if __name__ == "__main__":
    main()
