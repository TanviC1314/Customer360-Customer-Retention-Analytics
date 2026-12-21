"""Churn prediction REST API — Flask endpoint for real-time scoring (Phase 2 extension).

Exposes the champion XGBoost model as a JSON API so downstream systems (CRM,
data warehouse, marketing automation) can request churn scores without running
the full Python pipeline.

Endpoints:
  POST /predict         — score one or more customers
  GET  /health          — liveness check
  GET  /model-info      — model metadata

The model is loaded once at startup from the trained pipeline artifact.
If no artifact exists the server trains on startup (first-run mode).

Run:
    python -m src.prediction_api          # default port 5050
    python -m src.prediction_api --port 8080

Request body (POST /predict):
    {
      "customers": [
        {"tenure_months": 12, "contract": "Month-to-month",
         "monthly_charges": 65.0, "internet_service": "Fiber optic",
         "payment_method": "Electronic check",
         "paperless_billing": "Yes", "senior_citizen": 0,
         ... (any feature in the model)}
      ]
    }

Response:
    {
      "predictions": [
        {"churn_probability": 0.73, "churn_flag": 1, "risk_band": "High"}
      ],
      "model": "XGBoost",
      "threshold": 0.5
    }
"""

from __future__ import annotations

import argparse
import datetime
import os

import pandas as pd

from . import config, feature_engineering as fe, model_training as mt

_pipe = None  # module-level cached pipeline


def _get_or_train_pipe():
    global _pipe
    if _pipe is not None:
        return _pipe
    df = mt.load_modelling_data()
    X, y = fe.get_feature_matrix(df)
    X_train, X_test, y_train, y_test = fe.split_data(X, y)
    models = mt.get_models(y_train)
    pipes  = mt.fit_models(models, X_train, y_train)
    from sklearn.metrics import roc_auc_score
    _pipe = max(pipes.values(), key=lambda p: roc_auc_score(y_test, p.predict_proba(X_test)[:, 1]))
    return _pipe


def predict(customers: list[dict], threshold: float = 0.5) -> dict:
    """Score a list of customer dicts. Returns prediction dicts."""
    if not customers:
        return {"predictions": [], "model": "XGBoost", "threshold": threshold}

    pipe = _get_or_train_pipe()
    df   = pd.DataFrame(customers)

    # Fill missing columns with sensible defaults so the pipeline doesn't break
    df = fe.engineer_features(df) if hasattr(fe, "engineer_features") else df
    try:
        X, _ = fe.get_feature_matrix(df)
    except Exception:
        # If target column is missing, add a dummy
        df[config.TARGET] = 0
        X, _ = fe.get_feature_matrix(df)

    probs = pipe.predict_proba(X)[:, 1]
    flags = (probs >= threshold).astype(int)
    bands = ["High" if p >= 0.5 else "Medium" if p >= 0.3 else "Low" for p in probs]

    predictions = [
        {"churn_probability": round(float(p), 4), "churn_flag": int(f), "risk_band": b}
        for p, f, b in zip(probs, flags, bands)
    ]
    return {
        "predictions": predictions,
        "model": type(pipe.named_steps["model"]).__name__,
        "threshold": threshold,
        "scored_at": str(datetime.datetime.utcnow()),
    }


def create_app(threshold: float = 0.5):
    """Create and return the Flask application."""
    try:
        from flask import Flask, jsonify, request
    except ImportError:
        raise ImportError("Flask is required to run the prediction API. Run: pip install flask")

    app = Flask(__name__)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "service": "Customer360 Churn API"})

    @app.get("/model-info")
    def model_info():
        pipe = _get_or_train_pipe()
        return jsonify({
            "model_class": type(pipe.named_steps["model"]).__name__,
            "default_threshold": threshold,
            "features": list(fe.get_feature_matrix(mt.load_modelling_data())[0].columns),
        })

    @app.post("/predict")
    def predict_endpoint():
        body = request.get_json(silent=True) or {}
        customers = body.get("customers", [])
        if not isinstance(customers, list):
            return jsonify({"error": "customers must be a list"}), 400
        result = predict(customers, threshold=threshold)
        return jsonify(result)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer360 churn prediction API")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    print(f"Starting Customer360 Churn API on port {args.port} ...")
    print(f"Decision threshold: {args.threshold}")
    app = create_app(threshold=args.threshold)
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
