# Model monitoring baseline (Phase 2)

_Captured on 2026-12-10 by `python -m src.model_monitoring`._

## Model

| Parameter | Value |
|---|---|
| Model class | XGBClassifier |
| Train size | 5,634 |
| Test size | 1,409 |

## Performance baseline (test set)

| Metric | Baseline | Alert threshold |
|---|---|---|
| AUC | 0.8444 | < 0.8144 |
| Gini | 0.6888 | < 0.6388 |
| KS | 0.5236 | < 0.4736 |
| Precision @ 0.5 | 0.6633 | — |
| Recall @ 0.5 | 0.5214 | — |

## Prediction distribution baseline

| Percentile | Value |
|---|---|
| Mean ± std | 0.266 ± 0.256 |
| p5 / p95 | 0.008 / 0.771 |
| Median (p50) | 0.175 |

## PSI alert levels

| PSI | Interpretation |
|---|---|
| < 0.10 | No significant change |
| 0.10 – 0.20 | Minor shift — monitor |
| > 0.20 | Significant drift — investigate / retrain |

Baseline JSON saved to `reports/tables/model_monitoring_baseline.json`.
