"""Training-only feature audits and temporal ablations for inspection grades.

The module describes candidate features without changing the final model or
using validation/test outcomes. Categorical and binned outcome rates are
associations in the eligible training population, not causal effects.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

try:
    from .model_workflow import (
        CATEGORICAL_FEATURES,
        DATE_COLUMN,
        FEATURES,
        GRADE_COLUMN,
        GRADE_DATE_COLUMN,
        NUMERIC_FEATURES,
        TARGET_NAME,
        _eligible_rows,
        _make_pipeline,
        _normalize_columns,
    )
except ImportError:
    from model_workflow import (
        CATEGORICAL_FEATURES,
        DATE_COLUMN,
        FEATURES,
        GRADE_COLUMN,
        GRADE_DATE_COLUMN,
        NUMERIC_FEATURES,
        TARGET_NAME,
        _eligible_rows,
        _make_pipeline,
        _normalize_columns,
    )

CONTEXT_FEATURES = [
    "boro", "cuisine_description", "inspection_type", "latitude", "longitude",
    "month_sin", "month_cos", "weekday",
]
HISTORY_FEATURES = ["prior_visit_count", "days_since_prior", "has_history"]
FEATURE_GROUPS = {
    "context_only": CONTEXT_FEATURES,
    "history_only": HISTORY_FEATURES,
    "all_features": FEATURES,
    "no_cuisine": [feature for feature in FEATURES if feature != "cuisine_description"],
    "no_inspection_type": [feature for feature in FEATURES if feature != "inspection_type"],
}



def _training_population(features: pd.DataFrame) -> pd.DataFrame:
    """Apply model eligibility only to pre-2024 rows with training-mature labels."""
    date_source = DATE_COLUMN if DATE_COLUMN in features else "INSPECTION DATE"
    if date_source not in features:
        raise ValueError("features must include inspection_date")
    # Read inspection dates to form the temporal boundary first. Outcome fields
    # on validation/test rows are never passed to model eligibility or auditing.
    dates = pd.to_datetime(features[date_source], errors="coerce")
    pre_2024 = features.loc[dates < pd.Timestamp("2024-01-01")].copy()
    pre_2024 = _normalize_columns(pre_2024)
    eligible = _eligible_rows(pre_2024)
    grade_dates = pd.to_datetime(eligible[GRADE_DATE_COLUMN], errors="coerce")
    eligible = eligible.loc[grade_dates.dt.normalize() <= pd.Timestamp("2023-12-31")].copy()
    if eligible.empty:
        raise ValueError("No eligible training rows mature by 2023-12-31")
    eligible[TARGET_NAME] = eligible[GRADE_COLUMN].isin(["B", "C"]).astype(int)
    missing = [feature for feature in FEATURES if feature not in eligible]
    if missing:
        raise ValueError("features must be built by model_workflow.build_features; missing: " + ", ".join(missing))
    return eligible


def _feature_profile(train: pd.DataFrame) -> pd.DataFrame:
    """Report training-only missingness, type, and cardinality for each feature."""
    rows = []
    for feature in FEATURES:
        values = train[feature]
        missing = int(values.isna().sum())
        is_numeric = feature in NUMERIC_FEATURES
        rows.append({
            "feature": feature,
            "feature_role": "numeric" if is_numeric else "categorical",
            "n_rows": int(len(train)),
            "n_missing": missing,
            "pct_missing": 100 * missing / len(train) if len(train) else np.nan,
            "n_distinct_nonmissing": int(values.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def _categorical_support(train: pd.DataFrame) -> pd.DataFrame:
    """Count each category and its observed A versus B/C training outcomes."""
    records = []
    for feature in CATEGORICAL_FEATURES:
        values = train[feature].astype("string").fillna("(missing)")
        view = pd.DataFrame({"category": values, "target_bc": train[TARGET_NAME].to_numpy()})
        for category, group in view.groupby("category", dropna=False, sort=True):
            n_bc = int(group["target_bc"].sum())
            n = int(len(group))
            records.append({
                "feature": feature, "category": str(category), "n": n,
                "n_A": n - n_bc, "n_BC": n_bc,
                "bc_share": n_bc / n if n else np.nan,
            })
    return pd.DataFrame(records, columns=["feature", "category", "n", "n_A", "n_BC", "bc_share"])



def _numeric_bins(train: pd.DataFrame) -> pd.DataFrame:
    """Create quantile-bin counts and B/C shares for numeric candidate features."""
    records = []
    for feature in NUMERIC_FEATURES:
        values = pd.to_numeric(train[feature], errors="coerce")
        valid = values.notna()
        distinct = int(values.loc[valid].nunique())
        if distinct < 2:
            continue
        bin_count = min(10, distinct)
        bins = pd.qcut(values.loc[valid], q=bin_count, duplicates="drop")
        view = pd.DataFrame({"bin": bins.astype("string"), "target_bc": train.loc[valid, TARGET_NAME].to_numpy()})
        for label, group in view.groupby("bin", dropna=False, sort=False):
            n = int(len(group))
            n_bc = int(group["target_bc"].sum())
            records.append({
                "feature": feature, "quantile_bin": str(label), "n": n,
                "n_A": n - n_bc, "n_BC": n_bc,
                "bc_share": n_bc / n if n else np.nan,
            })
    return pd.DataFrame(records, columns=["feature", "quantile_bin", "n", "n_A", "n_BC", "bc_share"])


def _numeric_redundancy(train: pd.DataFrame) -> pd.DataFrame:
    """Measure pairwise Spearman redundancy with pairwise nonmissing counts."""
    numeric = train[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    correlation = numeric.corr(method="spearman")
    records = []
    for i, left in enumerate(NUMERIC_FEATURES):
        for right in NUMERIC_FEATURES[i + 1:]:
            pair = numeric[[left, right]].dropna()
            rho = correlation.loc[left, right]
            if pd.notna(rho):
                records.append({"feature_a": left, "feature_b": right,
                                "spearman_rho": float(rho), "n_pairwise": int(len(pair))})
    return pd.DataFrame(records, columns=["feature_a", "feature_b", "spearman_rho", "n_pairwise"])


def _history_coverage(train: pd.DataFrame) -> pd.DataFrame:
    """Summarize the availability and scale of strictly prior visit history."""
    frame = train.copy()
    frame["year"] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce").dt.year
    frame["has_prior"] = pd.to_numeric(frame["has_history"], errors="coerce").fillna(0).gt(0)
    rows = []
    for year, group in [("all_training", frame), *list(frame.groupby("year", dropna=False))]:
        n = len(group)
        rows.append({
            "year": year, "n_visits": n,
            "n_with_history": int(group["has_prior"].sum()),
            "history_coverage": float(group["has_prior"].mean()) if n else np.nan,
            "median_prior_visit_count": pd.to_numeric(group["prior_visit_count"], errors="coerce").median(),
            "median_days_since_prior": pd.to_numeric(group["days_since_prior"], errors="coerce").median(),
        })
    return pd.DataFrame(rows)


def _temporal_folds(train: pd.DataFrame) -> list[dict[str, Any]]:
    """Create up to two expanding-window 2022/2023 folds with mature labels."""
    dates = pd.to_datetime(train[DATE_COLUMN], errors="coerce")
    grade_dates = pd.to_datetime(train[GRADE_DATE_COLUMN], errors="coerce").dt.normalize()
    years = dates.dt.year
    folds = []
    for eval_year in [2022, 2023]:
        fit = train.loc[(years < eval_year) & (grade_dates <= pd.Timestamp(eval_year - 1, 12, 31))].copy()
        evaluate = train.loc[(years == eval_year) & (grade_dates <= pd.Timestamp(eval_year, 12, 31))].copy()
        if fit[TARGET_NAME].nunique() < 2 or evaluate[TARGET_NAME].nunique() < 2:
            continue
        if evaluate[DATE_COLUMN].max() >= pd.Timestamp("2024-01-01"):
            raise AssertionError("Feature audit evaluation rows must be strictly before 2024")
        folds.append({"eval_year": eval_year, "fit": fit, "evaluate": evaluate})
    return folds[:2]



def _restricted_pipeline(selected: list[str]):
    """Clone the model pipeline and restrict its same preprocessors to a feature group."""
    model = clone(_make_pipeline())
    transformer = model.named_steps["preprocess"]
    restricted = []
    for name, estimator, columns in transformer.transformers:
        selected_columns = [column for column in columns if column in selected]
        if selected_columns:
            restricted.append((name, estimator, selected_columns))
    transformer.set_params(transformers=restricted)
    return model


def _evaluate_fold_group(fold: dict[str, Any], group_name: str, selected: list[str]) -> dict[str, Any]:
    """Fit one fixed logistic ablation and measure its held-out training-year fold."""
    fit = fold["fit"]
    evaluate = fold["evaluate"]
    if evaluate[DATE_COLUMN].max() >= pd.Timestamp("2024-01-01"):
        raise AssertionError("Validation/test years must never enter feature-audit fitting folds")
    model = _restricted_pipeline(selected)
    model.fit(fit[selected], fit[TARGET_NAME])
    probabilities = model.predict_proba(evaluate[selected])[:, list(model.named_steps["model"].classes_).index(1)]
    labels = evaluate[TARGET_NAME].to_numpy(dtype=int)
    return {
        "feature_group": group_name, "eval_year": int(fold["eval_year"]),
        "fit_n": int(len(fit)), "fit_n_A": int((fit[TARGET_NAME] == 0).sum()),
        "fit_n_BC": int((fit[TARGET_NAME] == 1).sum()),
        "eval_n": int(len(evaluate)), "eval_n_A": int((labels == 0).sum()),
        "eval_n_BC": int((labels == 1).sum()),
        "eval_max_inspection_date": evaluate[DATE_COLUMN].max(),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
    }


def _ablation_tables(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run fixed feature-group diagnostics on at most two temporal folds."""
    folds = _temporal_folds(train)
    records = [
        _evaluate_fold_group(fold, group, selected)
        for fold in folds
        for group, selected in FEATURE_GROUPS.items()
    ]
    by_fold = pd.DataFrame(records, columns=[
        "feature_group", "eval_year", "fit_n", "fit_n_A", "fit_n_BC",
        "eval_n", "eval_n_A", "eval_n_BC", "eval_max_inspection_date",
        "average_precision", "roc_auc", "brier",
    ])
    if by_fold.empty:
        summary = pd.DataFrame(columns=[
            "feature_group", "n_folds", "average_precision_mean", "average_precision_std",
            "roc_auc_mean", "roc_auc_std", "brier_mean", "brier_std",
        ])
    else:
        summary = (by_fold.groupby("feature_group", sort=False)
                   .agg(n_folds=("eval_year", "nunique"),
                        average_precision_mean=("average_precision", "mean"),
                        average_precision_std=("average_precision", "std"),
                        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                        brier_mean=("brier", "mean"), brier_std=("brier", "std"))
                   .reset_index())
    return by_fold, summary



def _plot_numeric_bins(bins: pd.DataFrame, outdir: Path) -> None:
    """Plot training B/C share across numeric quantile bins."""
    available = [feature for feature in NUMERIC_FEATURES if feature in set(bins.get("feature", []))]
    if not available:
        return
    columns = 2
    rows = int(np.ceil(len(available) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.2 * rows), squeeze=False)
    for ax, feature in zip(axes.flat, available):
        table = bins.loc[bins["feature"].eq(feature)].reset_index(drop=True)
        ax.plot(np.arange(len(table)), table["bc_share"], marker="o", color="#315a7d")
        ax.set(title=feature, xlabel="Quantile bin (low to high)", ylabel="Observed B/C share", ylim=(0, 1))
        ax.set_xticks(np.arange(len(table)))
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(available):]:
        ax.remove()
    fig.suptitle("Training-only B/C share across numeric feature bins", y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "numeric_feature_binned_bc_share.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation(summary: pd.DataFrame, outdir: Path) -> None:
    """Plot temporal-fold ablation AP and Brier means with fold spread."""
    if summary.empty:
        return
    labels = summary["feature_group"].tolist()
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, 0.7 * len(labels))))
    for ax, metric, std, title, color in [
        (axes[0], "average_precision_mean", "average_precision_std", "Average precision (higher is better)", "#527c9d"),
        (axes[1], "brier_mean", "brier_std", "Brier score (lower is better)", "#ba8050"),
    ]:
        spread = summary[std].fillna(0).to_numpy()
        ax.barh(y, summary[metric], xerr=spread, color=color, alpha=0.9, capsize=3)
        ax.set(title=title, xlabel=title, yticks=y, yticklabels=labels)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Training-only temporal ablation diagnostics (not model selection)")
    fig.tight_layout()
    fig.savefig(outdir / "temporal_feature_group_ablation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)



def _findings_text(
    train: pd.DataFrame, profile: pd.DataFrame, categories: pd.DataFrame,
    bins: pd.DataFrame, redundancy: pd.DataFrame, history: pd.DataFrame,
    ablation: pd.DataFrame,
) -> str:
    """Explain feature support, associations, redundancy, history, and ablation."""
    rare = profile.loc[profile["feature_role"].eq("categorical")].copy()
    rare_support = categories.groupby("feature")["n"].min() if not categories.empty else pd.Series(dtype=float)
    low_support = int(rare["feature"].map(rare_support).fillna(0).lt(10).sum()) if len(rare) else 0
    high_missing = profile.sort_values("pct_missing", ascending=False).head(3)
    missing_sentence = "No candidate features have missing values in this cohort."
    if len(high_missing) and high_missing["pct_missing"].max() > 0:
        detail = "; ".join(f"{r.feature}: {r.pct_missing:.1f}%" for r in high_missing.itertuples())
        missing_sentence = "Highest training missingness: " + detail + "."
    strongest = redundancy.assign(abs_rho=redundancy["spearman_rho"].abs()).sort_values(
        "abs_rho", ascending=False
    ).head(3)
    redundancy_sentence = "No numeric feature pairs had estimable Spearman correlations."
    if not strongest.empty:
        redundancy_sentence = "Largest numeric Spearman associations: " + "; ".join(
            f"{r.feature_a} vs {r.feature_b} (rho={r.spearman_rho:.2f}, n={r.n_pairwise})"
            for r in strongest.itertuples()
        ) + ". These describe redundancy, not causation."
    history_row = history.loc[history["year"].astype(str).eq("all_training")]
    history_sentence = "History coverage was not available."
    if not history_row.empty:
        row = history_row.iloc[0]
        history_sentence = (
            f"Strictly prior visit history is available for {int(row['n_with_history']):,}/"
            f"{int(row['n_visits']):,} visits ({row['history_coverage']:.1%}); "
            f"median prior visits={row['median_prior_visit_count']:.1f}."
        )
    folds = int(ablation["n_folds"].max()) if not ablation.empty else 0
    return "\n".join([
        "Feature audit teaching notes (eligible, label-mature training rows only):",
        f"- The audit uses {len(train):,} eligible pre-2024 inspections with final A/B/C labels available by 2023-12-31; B/C is the positive outcome.",
        f"- {missing_sentence}",
        f"- {low_support} of {len(rare)} categorical fields have at least one category supported by fewer than 10 visits. Small categories can produce noisy rates; the model's one-hot encoder groups categories below its training support threshold.",
        f"- Numeric bin and categorical B/C shares are descriptive training associations. They help students see patterns and support; they do not imply that changing a feature would change a grade.",
        f"- {redundancy_sentence}",
        f"- {history_sentence}",
        f"- Fixed feature-group ablations use {folds} expanding temporal folds at most. Average precision is the ranking metric, ROC AUC summarizes ranking across thresholds, and Brier score summarizes probability error; fold-level counts and means/spreads are saved separately.",
        "- Ablations are diagnostics, not hyperparameter tuning or a search for a winning final model. They use the same LogisticRegression family and preprocessing settings as the main workflow, restricted to each named feature group. No validation/test labels enter these folds.",
        "- Inspection type is constant in the exact cycle re-inspection target population; keeping it in the schema adds no variation. Cuisine may encode population mix. Observed associations are predictive context, not causal effects or evidence of restaurant quality.",
    ]) + "\n"



def assess_features(features: pd.DataFrame, outdir: str | Path) -> dict[str, pd.DataFrame]:
    """Write deep, training-only feature audits and fixed temporal ablations."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    train = _training_population(features)
    max_train_date = pd.to_datetime(train[DATE_COLUMN], errors="coerce").max()
    if max_train_date >= pd.Timestamp("2024-01-01"):
        raise AssertionError("Feature audit training population must end before 2024")
    profile = _feature_profile(train)
    categories = _categorical_support(train)
    bins = _numeric_bins(train)
    redundancy = _numeric_redundancy(train)
    history = _history_coverage(train)
    ablation_folds, ablation_summary = _ablation_tables(train)
    for column in ["eval_max_inspection_date"]:
        if not ablation_folds.empty and (ablation_folds[column] >= pd.Timestamp("2024-01-01")).any():
            raise AssertionError("Temporal ablation evaluated on validation/test dates")
    tables = {
        "feature_profile": profile,
        "categorical_support": categories,
        "numeric_quantile_bins": bins,
        "numeric_spearman_redundancy": redundancy,
        "history_coverage": history,
        "temporal_ablation_by_fold": ablation_folds,
        "temporal_ablation_summary": ablation_summary,
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    _plot_numeric_bins(bins, out)
    _plot_ablation(ablation_summary, out)
    (out / "feature_findings.txt").write_text(
        _findings_text(train, profile, categories, bins, redundancy, history, ablation_summary),
        encoding="utf-8",
    )
    return tables


def _synthetic_check() -> None:
    """Check temporal isolation and feature-audit outputs on synthetic rows."""
    records = []
    for year in range(2019, 2026):
        for i in range(16):
            date = pd.Timestamp(year=year, month=2 + i % 8, day=10)
            grade = "B" if i % 3 == 0 else ("C" if i % 3 == 1 else "A")
            records.append({
                "camis": str(i), "inspection_date": date,
                "grade_date": date + pd.Timedelta(days=3), "grade": grade,
                "inspection_type": "Cycle Inspection / Re-inspection",
                "boro": ["Manhattan", "Queens"][i % 2],
                "cuisine_description": ["Cafe", "Thai", "Pizza", "Deli"][i % 4],
                "latitude": 40.65 + i / 1000, "longitude": -73.95 + i / 1000,
                "prior_visit_count": float((i + year) % 5),
                "days_since_prior": float((i * 11) % 100), "has_history": float(i % 2),
                "month_sin": np.sin(2 * np.pi * (date.month - 1) / 12),
                "month_cos": np.cos(2 * np.pi * (date.month - 1) / 12),
                "weekday": float(date.dayofweek),
            })
    frame = pd.DataFrame(records)
    assert frame.loc[frame.inspection_date < "2024-01-01", "grade_date"].max() <= pd.Timestamp("2023-12-31")
    with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
        first = assess_features(frame, first_dir)
        altered = frame.copy()
        future = altered["inspection_date"] >= pd.Timestamp("2024-01-01")
        altered.loc[future, "grade"] = "label-must-not-be-read"
        altered.loc[future, "grade_date"] = pd.NaT
        second = assess_features(altered, second_dir)
        pd.testing.assert_frame_equal(first["feature_profile"], second["feature_profile"])
        pd.testing.assert_frame_equal(first["temporal_ablation_by_fold"], second["temporal_ablation_by_fold"])
        fold_table = first["temporal_ablation_by_fold"]
        assert fold_table["eval_year"].nunique() <= 2
        if not fold_table.empty:
            assert fold_table["eval_max_inspection_date"].max() < pd.Timestamp("2024-01-01")
    print("Feature audit training-only checks passed.")



if __name__ == "__main__":
    _synthetic_check()

