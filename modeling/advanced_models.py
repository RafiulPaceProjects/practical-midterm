"""CS667 final: reproduce v1 logistic baseline, then add gradient boosting + MLP.

Reuses the v1 modules (eda_workflow.prepare_data, model_workflow.build_features,
_prepare_splits, _metrics, _threshold_f2) so the comparison is on identical
partitions, target, preprocessing and metrics. Only the final estimator changes.

Run (on Colab or any CPU box):
    python advanced_models.py --data-url <socrata csv> --out results
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import model_workflow as mw
from model_workflow import (
    FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_NAME,
    _prepare_splits, _metrics, _threshold_f2,
)
import eda_workflow


def make_pipeline(final_estimator):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", final_estimator)])


MODELS = {
    "baseline_logistic": make_pipeline(
        LogisticRegression(C=1, class_weight=None, max_iter=2000)),
    "gradient_boosting": make_pipeline(
        HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                       max_leaf_nodes=31, early_stopping=False,
                                       random_state=20261101)),
    "mlp": make_pipeline(
        MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                      alpha=1e-3, max_iter=1000, early_stopping=True,
                      random_state=20261101)),
}


def proba_positive(model, X):
    classes = list(model.named_steps["model"].classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, classes.index(1)]


def precision_at_k(y, p, k):
    """Precision among the top-k rows by score (capacity-bounded)."""
    if k >= len(y):
        return float(y.mean())
    order = np.argsort(-p)[:k]
    return float(y.iloc[order].mean()) if hasattr(y, "iloc") else float(y[order].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-url", default="https://data.cityofnewyork.us/api/views/43nn-pn8j/rows.csv?accessType=DOWNLOAD")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    raw_csv = Path("raw_snapshot.csv")
    if not raw_csv.exists():
        import time
        for attempt in range(6):
            try:
                print(f"downloading snapshot (attempt {attempt + 1}) ...")
                with urllib.request.urlopen(args.data_url, timeout=600) as r, raw_csv.open("wb") as w:
                    shutil.copyfileobj(r, w)
                break
            except Exception as e:
                print(f"  download failed: {e}")
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))

    raw = pd.read_csv(raw_csv, low_memory=False)
    rows, visits, audit = eda_workflow.prepare_data(raw)
    features = mw.build_features(visits)
    train, val, test = _prepare_splits(features, outdir)

    print(f"split sizes: train={len(train)} val={len(val)} test={len(test)}")
    print(f"test B/C prevalence = {test[TARGET_NAME].mean():.4f}")

    results = {}
    for name, model in MODELS.items():
        model.fit(train[FEATURES], train[TARGET_NAME])
        p_val = proba_positive(model, val[FEATURES])
        threshold, _ = _threshold_f2(val[TARGET_NAME].to_numpy(), p_val)
        p_test = proba_positive(model, test[FEATURES])
        m = _metrics(test[TARGET_NAME].to_numpy(), p_test, threshold)
        # ranking metrics + capacity
        k = max(1, int(0.05 * len(test)))  # 5% capacity for the report
        row = {
            "model": name,
            "roc_auc": m["roc_auc"],
            "average_precision": m["average_precision"],
            "brier": m["brier"],
            "val_threshold": threshold,
            "test_precision": m["precision"],
            "test_recall": m["recall"],
            "test_alert_rate": m["alert_rate"],
            "precision_at_5pct": precision_at_k(test[TARGET_NAME], p_test, k),
            "precision_at_500": precision_at_k(test[TARGET_NAME], p_test, 500),
        }
        results[name] = row
        print(json.dumps(row, indent=2, default=str))

    pd.DataFrame(results.values()).round(4).to_csv(outdir / "model_comparison.csv", index=False)
    print("\n== comparison (sorted by ROC-AUC) ==")
    print(pd.DataFrame(results.values()).sort_values("roc_auc", ascending=False).round(4).to_string(index=False))
    print(f"\nwrote {outdir / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
