"""Leakage-conscious training and inference for NYC restaurant inspections.

Input rows are one row per inspection. All history features are constructed
from prior inspection *dates* only; same-day visits are excluded because the
source has no reliable within-day timestamps or grade publication history.
"""
from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Any, Mapping

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "latitude", "longitude", "prior_visit_count", "days_since_prior",
    "has_history", "month_sin", "month_cos", "weekday",
]
CATEGORICAL_FEATURES = ["boro", "cuisine_description", "inspection_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_NAME = "target_bc"
DATE_COLUMN = "inspection_date"
ID_COLUMN = "camis"
GRADE_COLUMN = "grade"
GRADE_DATE_COLUMN = "grade_date"
TARGET_INSPECTION_TYPE = "Cycle Inspection / Re-inspection"
_TARGET_INSPECTION_TYPE_NORMALIZED = "cycle inspection / re-inspection"

# Accept raw NYC names as well as the normalized names used in the notebook.
_ALIASES = {
    "camis": ("camis", "CAMIS"),
    "inspection_date": ("inspection_date", "INSPECTION DATE"),
    "grade_date": ("grade_date", "GRADE DATE"),
    "grade": ("grade", "GRADE"),
    "grade_conflict": ("grade_conflict", "GRADE_CONFLICT"),
    "record_date": ("record_date", "RECORD DATE"),
    "inspection_type": ("inspection_type", "INSPECTION TYPE"),
    "boro": ("boro", "BORO"),
    "cuisine_description": ("cuisine_description", "cuisine", "CUISINE DESCRIPTION"),
    "latitude": ("latitude", "Latitude", "LATITUDE"),
    "longitude": ("longitude", "Longitude", "LONGITUDE"),
}



def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with recognized input columns mapped to canonical names."""
    out = frame.copy()
    for canonical, aliases in _ALIASES.items():
        if canonical in out.columns:
            continue
        for alias in aliases:
            if alias in out.columns:
                out[canonical] = out[alias]
                break
    return out


def _parse_dates(series: pd.Series) -> pd.Series:
    dates = pd.to_datetime(series, errors="coerce")
    # NYC's 1900 date is a placeholder, not a real visit.
    return dates.mask(dates <= pd.Timestamp("1900-01-01"))


def _numeric_coordinate(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def _clean_categorical(series: pd.Series, *, boro: bool = False) -> pd.Series:
    """Normalize categorical columns to plain object strings and np.nan."""
    values = series.astype("string").str.strip()
    missing_like = values.str.casefold().isin({"", "nan", "none", "<na>", "n/a", "null"})
    values = values.mask(missing_like, pd.NA)
    if boro:
        values = values.mask(values.str.casefold().eq("0"), pd.NA)
    return values.astype(object).where(values.notna(), np.nan)


def _normalized_inspection_type(series: pd.Series) -> pd.Series:
    """Normalize case and whitespace for exact target-domain comparisons."""
    return (series.astype("string").str.replace(r"\s+", " ", regex=True)
            .str.strip().str.casefold())


def _add_history_features(out: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly earlier date counts and the most recent prior date."""
    out["prior_visit_count"] = 0.0
    out["days_since_prior"] = np.nan
    out["has_history"] = 0.0
    valid = out[ID_COLUMN].notna() & out[DATE_COLUMN].notna()
    if not valid.any():
        return out

    keyed = out.loc[valid, [ID_COLUMN, DATE_COLUMN]].copy()
    by_date = (
        keyed.groupby([ID_COLUMN, DATE_COLUMN], sort=True, dropna=False)
        .size().rename("visits_on_date").reset_index()
        .sort_values([ID_COLUMN, DATE_COLUMN], kind="mergesort")
    )
    groups = by_date.groupby(ID_COLUMN, sort=False, dropna=False)
    by_date["prior_visit_count"] = (
        groups["visits_on_date"].cumsum() - by_date["visits_on_date"]
    ).astype(float)
    by_date["prior_date"] = groups[DATE_COLUMN].shift(1)
    by_date["days_since_prior"] = (
        by_date[DATE_COLUMN] - by_date["prior_date"]
    ).dt.days.astype(float)
    by_date["has_history"] = by_date["prior_date"].notna().astype(float)
    mapped = out.loc[valid, [ID_COLUMN, DATE_COLUMN]].merge(
        by_date[[ID_COLUMN, DATE_COLUMN, "prior_visit_count",
                 "days_since_prior", "has_history"]],
        on=[ID_COLUMN, DATE_COLUMN], how="left", sort=False,
        validate="many_to_one",
    )
    history_columns = ["prior_visit_count", "days_since_prior", "has_history"]
    out.loc[valid, history_columns] = mapped[history_columns].to_numpy()
    return out



def _add_calendar_and_context_features(out: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar fields and normalize current context columns."""
    month = out[DATE_COLUMN].dt.month.astype(float)
    weekday = out[DATE_COLUMN].dt.dayofweek.astype(float)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    out["weekday"] = weekday
    for col in ("latitude", "longitude"):
        if col not in out:
            out[col] = np.nan
    for col in CATEGORICAL_FEATURES:
        if col not in out:
            out[col] = np.nan
    return out


def build_features(visits: pd.DataFrame) -> pd.DataFrame:
    """Add safe pre-inspection features to a copy of inspection-level visits.

    Required inputs: CAMIS, inspection_date. Context fields are optional and
    retained when present. Prior counts count earlier visit records, while the
    prior date is the latest *strictly earlier calendar date*. Every visit on
    the same restaurant/date gets the same history, so same-day inspections
    cannot leak into one another. Historical grades, scores, and violations
    are never consumed because their publication/availability times are not
    reliably known.

    Current borough, cuisine, inspection type, and coordinates are used as
    context as recorded in the source; they may have been updated
    retrospectively, so a production inference snapshot should capture them
    as-of the prediction date.
    """
    out = _normalize_columns(visits)
    if DATE_COLUMN not in out:
        raise ValueError("visits must include inspection_date")
    if ID_COLUMN not in out:
        raise ValueError("visits must include camis")

    out[ID_COLUMN] = out[ID_COLUMN].astype("string").str.strip().replace("", pd.NA)

    out[DATE_COLUMN] = _parse_dates(out[DATE_COLUMN])
    if "latitude" in out:
        out["latitude"] = _numeric_coordinate(out["latitude"])
        out["latitude"] = out["latitude"].where(out["latitude"].between(40.49, 40.92))
    if "longitude" in out:
        out["longitude"] = _numeric_coordinate(out["longitude"])
        out["longitude"] = out["longitude"].where(out["longitude"].between(-74.26, -73.69))
    for col in CATEGORICAL_FEATURES:
        if col in out:
            out[col] = _clean_categorical(out[col], boro=(col == "boro"))
    out = _add_history_features(out)
    return _add_calendar_and_context_features(out)


def _grade_conflict_mask(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(False, index=pd.RangeIndex(0))
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype("string").str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "conflict"}
    ).fillna(False)



def _eligible_rows(features: pd.DataFrame) -> pd.DataFrame:
    f = _normalize_columns(features)
    required = [ID_COLUMN, DATE_COLUMN, GRADE_DATE_COLUMN, GRADE_COLUMN, "inspection_type"]
    missing = [c for c in required if c not in f]
    if missing:
        raise ValueError("features missing required target columns: " + ", ".join(missing))
    f[DATE_COLUMN] = _parse_dates(f[DATE_COLUMN])
    f[GRADE_DATE_COLUMN] = pd.to_datetime(f[GRADE_DATE_COLUMN], errors="coerce")
    if "record_date" in f:
        f["record_date"] = pd.to_datetime(f["record_date"], errors="coerce")
    f[GRADE_COLUMN] = f[GRADE_COLUMN].astype("string").str.strip().str.upper()
    f["inspection_type"] = _clean_categorical(f["inspection_type"])
    f["_year"] = f[DATE_COLUMN].dt.year
    is_abc = f[GRADE_COLUMN].isin(["A", "B", "C"])
    in_target_scope = _normalized_inspection_type(f["inspection_type"]).eq(
        _TARGET_INSPECTION_TYPE_NORMALIZED
    )
    if "grade_conflict" in f:
        conflict = _grade_conflict_mask(f["grade_conflict"])
    else:
        conflict = pd.Series(False, index=f.index)
    valid_id = f[ID_COLUMN].notna() & f[ID_COLUMN].astype("string").str.strip().ne("")
    valid_date = f[DATE_COLUMN].notna()
    valid_type = f["inspection_type"].notna()
    grade_date_valid = (
        f[GRADE_DATE_COLUMN].notna()
        & f[GRADE_DATE_COLUMN].ge(f[DATE_COLUMN])
    )
    if "record_date" in f and f["record_date"].notna().any():
        snapshot_max = f["record_date"].max()
        grade_date_valid &= f[GRADE_DATE_COLUMN].le(snapshot_max)
    eligible = valid_id & valid_date & valid_type & in_target_scope & is_abc & ~conflict & grade_date_valid
    result = f.loc[eligible].copy()
    # Normalize accepted case/spacing variants to the single model category.
    result["inspection_type"] = TARGET_INSPECTION_TYPE
    return result



def _cohort_audit(features: pd.DataFrame) -> pd.DataFrame:
    """Partition each date cohort into eligible labels or one exclusion reason."""
    f = _normalize_columns(features)
    if DATE_COLUMN not in f:
        raise ValueError("features must include inspection_date for cohort audit")
    f[DATE_COLUMN] = _parse_dates(f[DATE_COLUMN])
    if GRADE_DATE_COLUMN not in f:
        f[GRADE_DATE_COLUMN] = pd.NaT
    f[GRADE_DATE_COLUMN] = pd.to_datetime(f[GRADE_DATE_COLUMN], errors="coerce")
    if "record_date" in f:
        f["record_date"] = pd.to_datetime(f["record_date"], errors="coerce")
    f[GRADE_COLUMN] = (f[GRADE_COLUMN].astype("string").str.strip().str.upper()
                       if GRADE_COLUMN in f else pd.Series(pd.NA, index=f.index, dtype="string"))
    f["inspection_type"] = (_clean_categorical(f["inspection_type"])
                             if "inspection_type" in f else pd.Series(np.nan, index=f.index))
    f["_split"] = np.select(
        [f[DATE_COLUMN] < pd.Timestamp("2024-01-01"),
         f[DATE_COLUMN].between("2024-01-01", "2024-12-31", inclusive="both"),
         f[DATE_COLUMN] >= pd.Timestamp("2025-01-01")],
        ["train", "validation", "test"], default="outside_or_invalid_date",
    )
    if "grade_conflict" in f:
        conflict = _grade_conflict_mask(f["grade_conflict"])
    else:
        conflict = pd.Series(False, index=f.index)
    valid_id = (f[ID_COLUMN].notna() & f[ID_COLUMN].astype("string").str.strip().ne("")
                if ID_COLUMN in f else pd.Series(False, index=f.index))
    valid_date = f[DATE_COLUMN].notna()
    valid_type = f["inspection_type"].notna()
    target_type = _normalized_inspection_type(f["inspection_type"]).eq(
        _TARGET_INSPECTION_TYPE_NORMALIZED
    )
    is_abc = f[GRADE_COLUMN].isin(["A", "B", "C"])
    grade_day = f[GRADE_DATE_COLUMN].dt.normalize()
    grade_date_valid = f[GRADE_DATE_COLUMN].notna() & f[GRADE_DATE_COLUMN].ge(f[DATE_COLUMN])
    if "record_date" in f and f["record_date"].notna().any():
        grade_date_valid &= f[GRADE_DATE_COLUMN].le(f["record_date"].max())

    # Exclusions are assigned in sequence, so the row counts partition each cohort.
    bad_id = ~valid_id
    bad_date = valid_id & ~valid_date
    missing_type = valid_id & valid_date & ~valid_type
    outside_scope = valid_id & valid_date & valid_type & ~target_type
    in_scope = valid_id & valid_date & valid_type & target_type
    non_abc = in_scope & ~is_abc
    grade_conflict = in_scope & is_abc & conflict
    invalid_grade_date = in_scope & is_abc & ~conflict & ~grade_date_valid
    label_ready = in_scope & is_abc & ~conflict & grade_date_valid

    records = []
    for split in ("train", "validation", "test", "outside_or_invalid_date"):
        cohort = f["_split"].eq(split)
        cutoff = {
            "train": pd.Timestamp("2023-12-31"),
            "validation": pd.Timestamp("2024-12-31"),
        }.get(split)
        late = cohort & label_ready & grade_day.gt(cutoff) if cutoff is not None else pd.Series(False, index=f.index)
        eligible = cohort & label_ready & ~late
        records.append({
            "split": split,
            "inspection_rows": int(cohort.sum()),
            "eligible_labeled_rows": int(eligible.sum()),
            "late_label_exclusions": int(late.sum()),
            "excluded_invalid_id": int((cohort & bad_id).sum()),
            "excluded_invalid_inspection_date": int((cohort & bad_date).sum()),
            "excluded_missing_inspection_type": int((cohort & missing_type).sum()),
            "excluded_outside_cycle_reinspection": int((cohort & outside_scope).sum()),
            "excluded_non_ABC_grade": int((cohort & non_abc).sum()),
            "excluded_grade_conflict": int((cohort & grade_conflict).sum()),
            "excluded_missing_or_invalid_grade_date": int((cohort & invalid_grade_date).sum()),
        })
    return pd.DataFrame(records)


def _make_pipeline() -> Pipeline:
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
    return Pipeline([
        ("preprocess", prep),
        ("model", LogisticRegression(C=1, class_weight=None, max_iter=2000)),
    ])


def _positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    classes = list(model.named_steps["model"].classes_)
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return model.predict_proba(X)[:, classes.index(1)]


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else None
    return {
        "n": int(len(y)), "prevalence": float(np.mean(y)) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if len(y) else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
        "log_loss": float(log_loss(y, p, labels=[0, 1])) if len(y) else None,
        "threshold": float(threshold),
        "recall": float(recall_score(y, pred, zero_division=0)) if len(y) else None,
        "precision": float(precision_score(y, pred, zero_division=0)) if len(y) else None,
        "specificity": specificity,
        "f1": float(f1_score(y, pred, zero_division=0)) if len(y) else None,
        "f2": _fbeta(y, pred, beta=2),
        "alert_rate": float(np.mean(pred)) if len(y) else None,
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


def _fbeta(y: np.ndarray, pred: np.ndarray, beta: float) -> float:
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    denom = beta * beta * p + r
    return float((1 + beta * beta) * p * r / denom) if denom else 0.0



def _cluster_bootstrap(
    frame: pd.DataFrame, probabilities: np.ndarray, threshold: float,
    reps: int = 200, seed: int = 20261101,
) -> dict[str, Any]:
    """Cluster bootstrap by establishment, retaining all rows in sampled IDs."""
    if ID_COLUMN not in frame or frame[ID_COLUMN].notna().sum() == 0:
        return {metric: None for metric in ("roc_auc", "average_precision", "recall", "precision")}
    ids = frame[ID_COLUMN].fillna("__MISSING_ID__").astype(str).to_numpy()
    unique_ids = pd.unique(ids)
    rows_by_id = {key: np.flatnonzero(ids == key) for key in unique_ids}
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {k: [] for k in ("roc_auc", "average_precision", "recall", "precision")}
    y = frame[TARGET_NAME].to_numpy(dtype=int)
    for _ in range(reps):
        sampled = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        ix = np.concatenate([rows_by_id[key] for key in sampled])
        yy, pp = y[ix], probabilities[ix]
        if len(np.unique(yy)) == 2:
            vals["roc_auc"].append(float(roc_auc_score(yy, pp)))
        vals["average_precision"].append(float(average_precision_score(yy, pp)))
        pred = (pp >= threshold).astype(int)
        vals["recall"].append(float(recall_score(yy, pred, zero_division=0)))
        vals["precision"].append(float(precision_score(yy, pred, zero_division=0)))
    return {
        k: ([float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v else None)
        for k, v in vals.items()
    }


def _subgroup_metrics(frame: pd.DataFrame, probabilities: np.ndarray,
                      threshold: float, by: str) -> list[dict[str, Any]]:
    if by not in frame:
        return []
    records = []
    groups = frame[by].astype("string").fillna("(missing)").reset_index(drop=True)
    for value, positions in groups.groupby(groups, sort=True).groups.items():
        ix = np.asarray(list(positions), dtype=int)
        y = frame.iloc[ix][TARGET_NAME].to_numpy(dtype=int)
        p = probabilities[ix]
        m = _metrics(y, p, threshold)
        m[by] = str(value)
        records.append(m)
    return records


def _threshold_f2(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    candidates = np.arange(0.05, 0.951, 0.01)
    scored = [(_fbeta(y, (p >= t).astype(int), beta=2), float(t)) for t in candidates]
    # Higher threshold breaks ties to avoid unnecessary alerts when F2 is equal.
    score, threshold = max(scored, key=lambda item: (item[0], item[1]))
    return threshold, score



def _prepare_splits(features: pd.DataFrame, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit labels, require prebuilt features, and create fixed date splits."""
    print(
        "NOTE: the notebook has already explored/evaluated 2025+ records. "
        "This retrospective test is not an untouched prospective holdout; "
        "validate future performance on a later data snapshot."
    )
    print(f"Target scope: exact inspection type '{TARGET_INSPECTION_TYPE}' after case/whitespace normalization.")
    audit = _cohort_audit(features)
    audit.to_csv(outdir / "cohort_audit.csv", index=False)
    print("Cohort audit (includes late label exclusions):")
    print(audit.to_string(index=False))
    unbuilt = [col for col in FEATURES if col not in _normalize_columns(features)]
    if unbuilt:
        raise ValueError(
            "features must be passed through build_features(visits) before training; "
            "missing engineered/model columns: " + ", ".join(unbuilt)
        )

    f = _eligible_rows(features)
    f[TARGET_NAME] = f[GRADE_COLUMN].isin(["B", "C"]).astype(int)
    grade_day = f[GRADE_DATE_COLUMN].dt.normalize()
    train_mask = (f[DATE_COLUMN] < pd.Timestamp("2024-01-01")) & (grade_day <= pd.Timestamp("2023-12-31"))
    val_mask = (f[DATE_COLUMN] >= pd.Timestamp("2024-01-01")) & (f[DATE_COLUMN] < pd.Timestamp("2025-01-01")) & (grade_day <= pd.Timestamp("2024-12-31"))
    test_mask = f[DATE_COLUMN] >= pd.Timestamp("2025-01-01")
    train, val, test = f.loc[train_mask].copy(), f.loc[val_mask].copy(), f.loc[test_mask].copy()
    if train.empty or val.empty or test.empty:
        raise ValueError(
            f"Chronological split is empty: train={len(train)}, validation={len(val)}, test={len(test)}"
        )
    if train[TARGET_NAME].nunique() < 2:
        raise ValueError("Training data must contain both A and B/C outcome classes")
    if val[TARGET_NAME].nunique() < 2:
        raise ValueError("Validation data must contain both A and B/C outcome classes")
    return train, val, test


def _fit_logistic(train: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    """Fit the single fixed logistic model and fail on convergence warnings."""
    model = _make_pipeline()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train[FEATURES], train[TARGET_NAME])
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise RuntimeError("LogisticRegression did not converge: " + " | ".join(convergence))
    return model, convergence


def _save_threshold_scan(y: pd.Series, probabilities: np.ndarray, outdir: Path) -> None:
    """Write validation-only metrics across the fixed threshold grid."""
    rows = []
    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "precision": float(precision_score(y, predictions, zero_division=0)),
            "recall": float(recall_score(y, predictions, zero_division=0)),
            "f1": float(f1_score(y, predictions, zero_division=0)),
            "f2": _fbeta(y.to_numpy(), predictions, beta=2),
            "alert_rate": float(np.mean(predictions)),
        })
    pd.DataFrame(rows).to_csv(outdir / "validation_threshold_scan.csv", index=False)



def _plot_test_calibration(test: pd.DataFrame, probabilities: np.ndarray, outdir: Path) -> None:
    """Save reliability curve from the untouched test probabilities."""
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(6, 5))
    if test[TARGET_NAME].nunique() == 2:
        observed, predicted = calibration_curve(
            test[TARGET_NAME], probabilities, n_bins=10, strategy="quantile"
        )
        ax.plot(predicted, observed, marker="o", label="Test model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed B/C frequency",
           title="Test calibration (quantile bins)", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "calibration_test.png", dpi=160)
    plt.close(fig)


def _plot_test_ranking(test: pd.DataFrame, probabilities: np.ndarray,
                       metrics: dict[str, Any], outdir: Path) -> None:
    """Save test ROC and precision-recall curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if test[TARGET_NAME].nunique() == 2:
        fpr, tpr, _ = roc_curve(test[TARGET_NAME], probabilities)
        axes[0].plot(fpr, tpr, label=f"Logistic (AUC={metrics['roc_auc']:.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
        precision, recall, _ = precision_recall_curve(test[TARGET_NAME], probabilities)
        axes[1].plot(recall, precision, label=f"Logistic (AP={metrics['average_precision']:.3f})")
    else:
        axes[0].text(0.5, 0.5, "ROC requires both classes", ha="center", va="center")
        axes[1].text(0.5, 0.5, "PR curve requires both classes", ha="center", va="center")
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Test ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(outdir / "test_roc_pr.png", dpi=160)
    plt.close(fig)


def _plot_test_confusion(metrics: dict[str, Any], threshold: float, outdir: Path) -> None:
    """Save confusion matrix at the frozen validation threshold."""
    cm = np.asarray(metrics["confusion_matrix_tn_fp_fn_tp"]).reshape(2, 2)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=["A", "B/C"], yticklabels=["A", "B/C"],
           xlabel="Predicted", ylabel="Observed",
           title=f"Test confusion matrix (threshold={threshold:.2f})")
    for (i, j), count in np.ndenumerate(cm):
        ax.text(j, i, str(int(count)), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(outdir / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)


def _save_coefficients(model: Pipeline, outdir: Path) -> None:
    """Export transformed logistic coefficients and odds ratios."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    table["odds_ratio"] = np.exp(np.clip(table["coefficient"], -30, 30))
    table.sort_values("coefficient", ascending=False).to_csv(
        outdir / "logistic_coefficients.csv", index=False
    )



def _test_subgroups(test: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> tuple[dict[str, Any], ...]:
    """Return year, borough, cuisine, and cold-start test metrics."""
    test_eval = test.copy()
    test_eval["_probability"] = probabilities
    test_eval["_year_group"] = test_eval[DATE_COLUMN].dt.year.astype("Int64").astype(str)
    by_year = {
        str(year): _metrics(group[TARGET_NAME].to_numpy(), group["_probability"].to_numpy(), threshold)
        for year, group in test_eval.groupby("_year_group", dropna=False, sort=True)
    }
    by_boro = _subgroup_metrics(test_eval, probabilities, threshold, "boro")
    by_cuisine = _subgroup_metrics(test_eval, probabilities, threshold, "cuisine_description")
    by_history = _subgroup_metrics(test_eval, probabilities, threshold, "has_history")
    uncertainty = _cluster_bootstrap(test_eval, probabilities, threshold)
    return by_year, by_boro, by_cuisine, by_history, uncertainty


def _prevalence_reference(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    """Compute a non-model baseline using training prevalence only."""
    train_rate = float(train[TARGET_NAME].mean())
    return {
        "train_bc_prevalence": train_rate,
        "test_bc_prevalence": float(test[TARGET_NAME].mean()),
        "constant_train_prevalence_brier_on_test": float(
            brier_score_loss(test[TARGET_NAME], np.full(len(test), train_rate))
        ),
    }


def _save_reload_check(model: Pipeline, path: Path, val: pd.DataFrame,
                       test: pd.DataFrame, p_val: np.ndarray,
                       p_test: np.ndarray) -> bool:
    """Persist the model and assert identical validation/test probabilities."""
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    val_after = _positive_probability(reloaded, val[FEATURES])
    test_after = _positive_probability(reloaded, test[FEATURES])
    parity = bool(np.allclose(p_val, val_after, rtol=0.0, atol=1e-12)
                  and np.allclose(p_test, test_after, rtol=0.0, atol=1e-12))
    if not parity:
        raise AssertionError("Saved and reloaded pipeline predictions did not match")
    return parity



def _metadata(model_path: Path, threshold: float, convergence: list[str],
              reload_parity: bool) -> dict[str, Any]:
    """Describe the saved pipeline, target, split rules, and limitations."""
    return {
        "artifact": model_path.name,
        "threshold": threshold,
        "positive_class": {"label": "B or C", "value": 1},
        "negative_class": {"label": "A", "value": 0},
        "target_domain": {
            "inspection_type": TARGET_INSPECTION_TYPE,
            "normalization": "casefold text and collapse/trim whitespace before exact comparison",
        },
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "model": {"type": "LogisticRegression", "C": 1, "class_weight": None, "max_iter": 2000},
        "splits": {
            "train_inspection_date": "before 2024-01-01; grade_date <= 2023-12-31",
            "validation_inspection_date": "2024-01-01 through 2024-12-31; grade_date <= 2024-12-31",
            "test_inspection_date": "2025-01-01 onward; grade_date must be observed",
        },
        "label_rules": "Only final A/B/C grades on exact 'Cycle Inspection / Re-inspection' events (case/whitespace normalized), with valid CAMIS/date/type, non-conflicted rows, and grade_date on or after inspection_date are eligible. If record_date is present, grade_date must not exceed the maximum available record_date.",
        "feature_audit": {"inspection_type": "Retained in the feature schema for compatibility. It is constant within this target population and adds no variation or incremental information."},
        "point_in_time_rules": {
            "history": "prior inspection dates strictly earlier than the current calendar date; same-day visits excluded",
            "historical_grade_score_violation": "not used because publication/availability time is not reliably known",
            "current_context_caveat": "borough, cuisine, inspection_type, latitude, and longitude are used as currently recorded; retrospective source updates may differ from what was known at prediction time",
            "coordinates": "unparseable, non-finite, or outside the NYC bounds (latitude 40.49..40.92, longitude -74.26..-73.69) become missing values; rows are retained",
            "restaurant_id": "CAMIS is used only to build history and clustered uncertainty, never as a model feature",
        },
        "cold_start": "No eligible prior date produces prior_visit_count=0, has_history=0, and days_since_prior=NaN.",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "calibration": "Probabilities are evaluated, not post-hoc calibrated; see calibration_test.png.",
        "threshold_rule": "Maximum F2 on validation; ties select the higher threshold; frozen before test evaluation.",
        "test_exposure_caveat": "This retrospective evaluation uses a snapshot that informed study development; it is not an independent prospective test. Confirm performance on a future snapshot collected after the model and threshold are fixed.",
        "convergence_warnings": convergence,
        "save_reload_prediction_parity": reload_parity,
    }


def _write_json_artifacts(outdir: Path, metrics: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Write metrics and inference metadata with strict JSON numbers."""
    (outdir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
    )
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
    )



def train_one_model(features: pd.DataFrame, outdir: str | Path) -> dict[str, Any]:
    """Fit one fixed model, set its operating threshold, and evaluate once.

    Study sequence: audit the target cohorts, fit on pre-2024 rows, select the
    threshold on 2024 validation rows, then score the retrospective 2025+
    holdout. The label population is restricted to exact cycle re-inspections
    with an A/B/C outcome. `features` must already come from
    `build_features(visits)` so history is computed before label filtering.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Prepare and fit using the locked chronological partitions.
    train, validation, test = _prepare_splits(features, outdir)
    model, convergence = _fit_logistic(train)

    # Choose and document the validation threshold before opening test results.
    p_validation = _positive_probability(model, validation[FEATURES])
    threshold, validation_f2 = _threshold_f2(validation[TARGET_NAME].to_numpy(), p_validation)
    _save_threshold_scan(validation[TARGET_NAME], p_validation, outdir)

    # Score each partition and summarize held-out performance and uncertainty.
    p_train = _positive_probability(model, train[FEATURES])
    p_test = _positive_probability(model, test[FEATURES])
    train_metrics = _metrics(train[TARGET_NAME].to_numpy(), p_train, threshold)
    validation_metrics = _metrics(validation[TARGET_NAME].to_numpy(), p_validation, threshold)
    test_metrics = _metrics(test[TARGET_NAME].to_numpy(), p_test, threshold)
    by_year, by_boro, by_cuisine, by_history, uncertainty = _test_subgroups(
        test, p_test, threshold
    )

    # Export plots and coefficient descriptions without changing the model.
    _plot_test_calibration(test, p_test, outdir)
    _plot_test_ranking(test, p_test, test_metrics, outdir)
    _plot_test_confusion(test_metrics, threshold, outdir)
    _save_coefficients(model, outdir)

    # Assemble report files and verify the saved artifact can reproduce scores.
    metrics = {
        "threshold_selection": {
            "method": "maximum validation F2 on grid 0.05..0.95 by 0.01",
            "threshold": threshold,
            "validation_f2": validation_f2,
        },
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "test_cluster_bootstrap_95pct_ci": uncertainty,
        "test_by_year": by_year,
        "test_by_boro": by_boro,
        "test_by_cuisine": by_cuisine,
        "test_by_history_status": by_history,
        "prevalence_reference": _prevalence_reference(train, test),
        "counts": {"train": len(train), "validation": len(validation), "test": len(test)},
    }
    print(
        f"Rows: train={len(train):,}, validation={len(validation):,}, test={len(test):,}; "
        f"validation-selected threshold={threshold:.2f}; "
        f"test ROC-AUC={test_metrics['roc_auc']}, "
        f"PR-AUC={test_metrics['average_precision']}, "
        f"recall={test_metrics['recall']:.3f}, "
        f"precision={test_metrics['precision']:.3f}"
    )

    model_path = outdir / "restaurant_inspection_logistic.joblib"
    reload_parity = _save_reload_check(
        model, model_path, validation, test, p_validation, p_test
    )
    metadata = _metadata(model_path, threshold, convergence, reload_parity)
    _write_json_artifacts(outdir, metrics, metadata)
    return {"model": model, "metadata": metadata, "metrics": metrics, "artifact_path": model_path}


def predict_preinspection(
    bundle: Mapping[str, Any] | str | Path,
    context: pd.DataFrame | Mapping[str, Any],
    history: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Score one cycle re-inspection context row using eligible prior history.

    `bundle` may be the dict returned by train_one_model or a path to the
    saved joblib pipeline. `context` is a mapping or one-row DataFrame with
    CAMIS, inspection_date, and available context features. `history` contains
    earlier inspection-level rows. The function filters history to dates
    strictly earlier than the context date, then calls the identical feature
    builder. No CAMIS, target, grade, score, action, or violation column is
    sent to the model.
    """
    if isinstance(bundle, (str, Path)):
        model = joblib.load(bundle)
        metadata_path = Path(bundle).with_name("metadata.json")
        if not metadata_path.exists():
            raise ValueError("model metadata.json is required beside the saved pipeline")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        model = bundle.get("model", bundle)
        meta = bundle.get("metadata", {})
    if "threshold" not in meta:
        raise ValueError("bundle metadata must include the validation-selected threshold")
    if meta.get("features") != FEATURES:
        raise ValueError("bundle feature schema does not match this inference code")
    threshold = float(meta["threshold"])
    ctx = pd.DataFrame([dict(context)]) if isinstance(context, Mapping) else context.copy()
    if len(ctx) != 1:
        raise ValueError("context must contain exactly one inspection row")
    ctx = _normalize_columns(ctx)
    if ID_COLUMN not in ctx or DATE_COLUMN not in ctx:
        raise ValueError("context must include camis and inspection_date")
    if ctx[ID_COLUMN].isna().any() or ctx[ID_COLUMN].astype("string").str.strip().eq("").any():
        raise ValueError("context camis must be present")
    ctx[DATE_COLUMN] = _parse_dates(ctx[DATE_COLUMN])
    if ctx[DATE_COLUMN].isna().any():
        raise ValueError("context inspection_date must be a valid non-placeholder date")
    if "inspection_type" not in ctx or pd.isna(ctx.iloc[0]["inspection_type"]):
        raise ValueError("context inspection_type must be present")
    type_key = _normalized_inspection_type(pd.Series([ctx.iloc[0]["inspection_type"]])).iloc[0]
    if type_key != _TARGET_INSPECTION_TYPE_NORMALIZED:
        raise ValueError(
            "model domain requires exact 'Cycle Inspection / Re-inspection' inspection_type"
        )
    ctx["inspection_type"] = TARGET_INSPECTION_TYPE
    if history is None:
        history = pd.DataFrame(columns=ctx.columns)
    hist = _normalize_columns(history)
    if len(hist):
        if ID_COLUMN not in hist or DATE_COLUMN not in hist:
            raise ValueError("history must include camis and inspection_date")
        hist[DATE_COLUMN] = _parse_dates(hist[DATE_COLUMN])
        same_id = hist[ID_COLUMN].astype("string") == str(ctx.iloc[0][ID_COLUMN])
        hist = hist.loc[same_id & hist[DATE_COLUMN].lt(ctx.iloc[0][DATE_COLUMN])].copy()
    # Keep the one-row context as last row and use a unique marker to recover it.
    ctx["_inference_context_row"] = True
    hist["_inference_context_row"] = False
    combined = pd.concat([hist, ctx], ignore_index=True, sort=False)
    enriched = build_features(combined)
    row = enriched.loc[enriched["_inference_context_row"].fillna(False)].tail(1)
    if row.empty:
        raise RuntimeError("could not recover the inference context row")
    X = row[FEATURES]
    probability = float(_positive_probability(model, X)[0])
    return {"probability_bc": probability, "threshold": threshold,
            "flag_bc": bool(probability >= threshold),
            "features": row[FEATURES].iloc[0].where(pd.notna(row[FEATURES].iloc[0]), None).to_dict()}

