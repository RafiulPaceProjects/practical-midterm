"""Cleaning and exploratory analysis for NYC DOHMH inspection records.

The source has citation-level rows. These helpers preserve cleaned rows and
build a traceable event-level table for inspection visits.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVENT_KEYS = ["camis", "inspection_date", "inspection_type"]
DATE_COLUMNS = ["inspection_date", "grade_date", "record_date"]
STANDARD_COLUMNS = [
    "camis", "dba", "boro", "cuisine_description", "inspection_date",
    "action", "violation_code", "violation_description", "critical_flag",
    "score", "grade", "grade_date", "record_date", "inspection_type",
    "latitude", "longitude",
]
ACTION_LABELS = {
    "establishment closed by dohmh": "Closed",
    "establishment closed by dohmh violations were cited in the following area s and those requiring immediate action were addressed": "Closed",
    "establishment re opened by dohmh": "Reopened",
    "establishment re closed by dohmh": "Reclosed",
}


def _normalize_column(name: Any) -> str:
    """Convert a raw field name to lowercase snake_case."""
    text = str(name).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _normalized_action_key(value: Any) -> str | None:
    """Normalize punctuation and spacing for exact action-label matching."""
    if pd.isna(value) or not str(value).strip():
        return None
    return re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).strip()


def _canonical_action(value: Any) -> str:
    """Map known complete DOHMH action labels to canonical classes."""
    key = _normalized_action_key(value)
    if key is None:
        return "UNKNOWN"
    return ACTION_LABELS.get(key, "Other")


def _canonical_actions(values: pd.Series) -> pd.Series:
    """Vectorize exact DOHMH action-label normalization for citation rows."""
    keys = values.astype("string").str.strip().str.lower().str.replace(
        r"[^a-z0-9]+", " ", regex=True
    ).str.strip()
    mapped = keys.map(ACTION_LABELS).fillna("Other")
    return mapped.where(keys.notna(), pd.NA)



def _normalize_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, aliases, and the expected optional schema."""
    df = raw.copy()
    normalized = [_normalize_column(col) for col in df.columns]
    if len(set(normalized)) != len(normalized):
        duplicates = pd.Index(normalized)[pd.Index(normalized).duplicated()].unique().tolist()
        raise ValueError(f"Column normalization produced duplicate names: {duplicates}")
    df.columns = normalized
    aliases = {
        "zipcode": "zip_code", "zip": "zip_code", "lat": "latitude",
        "lon": "longitude", "long": "longitude", "critical": "critical_flag",
    }
    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    for column in STANDARD_COLUMNS:
        if column not in df:
            df[column] = pd.NA
    return df


def _clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim text values and convert blank strings to missing values."""
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)
    return df


def _parse_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Parse dates, remove 1900 placeholders, and report parse quality."""
    date_audit: dict[str, dict[str, int]] = {}
    for column in DATE_COLUMNS:
        nonnull_before = int(df[column].notna().sum())
        parsed = pd.to_datetime(df[column], errors="coerce")
        placeholder = parsed.notna() & parsed.dt.year.le(1900)
        date_audit[column] = {
            "non_null_before_parse": nonnull_before,
            "unparseable": int((df[column].notna() & parsed.isna()).sum()),
            "placeholder_dates": int(placeholder.sum()),
        }
        df[column] = parsed.mask(placeholder)
    return df, date_audit


def _clean_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize and clean citation rows before event aggregation."""
    input_rows = len(raw)
    df = _normalize_schema(raw)
    duplicate_rows = int(df.duplicated(keep="first").sum())
    df = df.drop_duplicates(keep="first").copy()
    df = _clean_text_columns(df)
    df, date_audit = _parse_dates(df)
    for column in ["score", "latitude", "longitude"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    invalid_dates = int(df["inspection_date"].isna().sum())
    df = df.dropna(subset=["inspection_date"]).copy()
    df["camis"] = df["camis"].astype("string").str.strip().replace("", pd.NA)
    audit = {
        "raw_rows": input_rows,
        "exact_duplicate_rows_removed": duplicate_rows,
        "rows_after_exact_deduplication": input_rows - duplicate_rows,
        "invalid_inspection_date_rows_removed": invalid_dates,
        "date_fields": date_audit,
    }
    return df, audit



def _event_field_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Aggregate repeated event fields and null fields with conflicting values."""
    group = df.groupby(EVENT_KEYS, dropna=False, sort=False)
    event_fields = [
        col for col in df.columns
        if col not in EVENT_KEYS + ["violation_code", "violation_description", "critical_flag"]
    ]
    visits = group[event_fields].first().join(group.size().rename("n_source_rows"))
    counts = group[event_fields].nunique(dropna=True)
    conflicts = counts.gt(1)
    conflict_counts = {col: int(conflicts[col].sum()) for col in event_fields if conflicts[col].any()}
    conflict_text = pd.Series("", index=visits.index, dtype="string")
    for column in event_fields:
        mask = conflicts[column]
        visits.loc[mask, column] = pd.NA
        if mask.any():
            visits[f"{column}_conflict"] = mask
            separator = conflict_text.ne("").map({True: ", ", False: ""})
            conflict_text = conflict_text + separator + mask.map({True: column, False: ""})
    visits["conflicting_fields"] = conflict_text
    visits["has_conflict"] = conflict_text.ne("")
    visits["grade_conflict"] = conflicts["grade"] if "grade" in conflicts else False
    visits["score_conflict"] = conflicts["score"] if "score" in conflicts else False
    visits["action_conflict"] = conflicts["action"] if "action" in conflicts else False
    visits["grade_date_conflict"] = conflicts["grade_date"] if "grade_date" in conflicts else False
    return visits, conflicts, conflict_counts


def _add_action_summary(df: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """Retain a source action label and add exact-label canonical action fields."""
    group = df.groupby(EVENT_KEYS, dropna=False, sort=False)
    canonical_rows = _canonical_actions(df["action"])
    canonical_group = df.assign(_canonical_action=canonical_rows).groupby(
        EVENT_KEYS, dropna=False, sort=False
    )["_canonical_action"]
    action_counts = canonical_group.nunique(dropna=True)
    canonical_first = canonical_group.first().rename("action")
    visits = visits.drop(columns=["action"], errors="ignore").join(
        group["action"].first().rename("action_raw")
    ).join(canonical_first)
    visits["action"] = visits["action"].fillna("UNKNOWN")
    visits["action_class"] = visits["action"].astype("string").str.lower()
    action_conflict = action_counts.gt(1).reindex(visits.index, fill_value=False)
    visits.loc[action_conflict.to_numpy(), "action"] = "CONFLICT"
    visits.loc[visits["action"].eq("CONFLICT"), "action_class"] = "conflict"
    return visits


def _citation_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count unique citation pairs and unique critical citation pairs per event."""
    citations = df[[*EVENT_KEYS, "violation_code", "violation_description", "critical_flag"]]
    present = citations["violation_code"].notna() | citations["violation_description"].notna()
    pairs = citations.loc[present].drop_duplicates(
        EVENT_KEYS + ["violation_code", "violation_description"]
    )
    violation_counts = pairs.groupby(EVENT_KEYS, dropna=False).size().rename("n_violations")
    critical = citations["critical_flag"].astype("string").str.strip().str.lower().isin(
        ["critical", "yes", "y", "true", "1"]
    )
    critical_pairs = citations.loc[critical & present].drop_duplicates(
        EVENT_KEYS + ["violation_code", "violation_description"]
    )
    critical_counts = critical_pairs.groupby(EVENT_KEYS, dropna=False).size().rename("n_critical")
    counts = pd.concat([violation_counts, critical_counts], axis=1).fillna(0).astype(int)
    return counts



def _timeline_features(visits: pd.DataFrame) -> pd.DataFrame:
    """Add prior-visit and prior-observed-transition dates at date grain."""
    visits = visits.copy()
    visits["same_day_ambiguous"] = False
    visits["timeline_incomplete_due_same_day"] = False
    if visits.empty:
        return visits
    same_day_size = visits.groupby(["camis", "inspection_date"], dropna=False)["inspection_type"].transform("size")
    visits["same_day_ambiguous"] = visits["camis"].notna() & same_day_size.gt(1)
    visits = visits.sort_values(["camis", "inspection_date", "inspection_type"], na_position="last", kind="stable")
    incomplete = visits.groupby("camis", dropna=False)["same_day_ambiguous"].transform("max").astype(bool)
    visits["timeline_incomplete_due_same_day"] = visits["camis"].notna() & incomplete
    return _add_date_lags(visits)


def _add_date_lags(visits: pd.DataFrame) -> pd.DataFrame:
    """Attach chronology from unique CAMIS dates without within-day ordering."""
    known_id = visits.loc[visits["camis"].notna()]
    daily = known_id[["camis", "inspection_date"]].drop_duplicates().sort_values(
        ["camis", "inspection_date"], kind="stable"
    )
    grouped_days = daily.groupby("camis", dropna=False)
    daily["previous_visit_date"] = grouped_days["inspection_date"].shift()
    daily_actions = (known_id.groupby(["camis", "inspection_date"], dropna=False)
                     .agg(action_count=("action_class", "nunique"), action_first=("action_class", "first"))
                     .reset_index())
    daily = daily.merge(daily_actions, on=["camis", "inspection_date"], validate="one_to_one")
    daily["daily_action"] = daily["action_first"].where(daily["action_count"].le(1), "MULTIPLE/AMBIGUOUS")
    daily["previous_visit_action"] = daily.groupby("camis", dropna=False)["daily_action"].shift()
    daily["days_since_previous_visit"] = (daily["inspection_date"] - daily["previous_visit_date"]).dt.days
    return _attach_transition_lags(visits, daily, known_id)


def _attach_transition_lags(
    visits: pd.DataFrame, daily: pd.DataFrame, known_id: pd.DataFrame
) -> pd.DataFrame:
    """Add the previous observed closure/reopening date and its action label."""
    transitions = known_id.loc[known_id["action_class"].isin(["closed", "reopened", "reclosed"])]
    transition_days = (transitions.groupby(["camis", "inspection_date"], dropna=False)
                       .agg(action_count=("action_class", "nunique"), action_first=("action", "first"))
                       .reset_index())
    transition_days["transition_action"] = transition_days["action_first"].where(
        transition_days["action_count"].le(1), "MULTIPLE/AMBIGUOUS"
    )
    daily = daily.merge(
        transition_days[["camis", "inspection_date", "transition_action"]],
        on=["camis", "inspection_date"], how="left", validate="one_to_one",
    )
    daily["transition_date"] = daily["inspection_date"].where(daily["transition_action"].notna())
    grouped = daily.groupby("camis", dropna=False)
    daily["previous_transition_date"] = grouped["transition_date"].ffill().groupby(
        daily["camis"], dropna=False
    ).shift()
    daily["previous_transition_action"] = grouped["transition_action"].ffill().groupby(
        daily["camis"], dropna=False
    ).shift()
    daily["days_since_previous_transition"] = (
        daily["inspection_date"] - daily["previous_transition_date"]
    ).dt.days
    lag_fields = [
        "camis", "inspection_date", "previous_visit_date", "previous_visit_action",
        "days_since_previous_visit", "previous_transition_date",
        "previous_transition_action", "days_since_previous_transition",
    ]
    visits = visits.merge(daily[lag_fields], on=["camis", "inspection_date"], how="left", validate="many_to_one")
    return visits



def _build_visits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build event rows, aggregate citations, and add chronology fields."""
    visits, _, conflict_counts = _event_field_summary(df)
    visits = _add_action_summary(df, visits)
    visits = visits.join(_citation_counts(df))
    visits[["n_violations", "n_critical"]] = visits[["n_violations", "n_critical"]].fillna(0).astype(int)
    visits = visits.reset_index()
    if visits.empty:
        return _empty_visits(), conflict_counts
    visits["coords"] = list(zip(visits["latitude"], visits["longitude"]))
    visits["year"] = visits["inspection_date"].dt.year
    visits = _timeline_features(visits)
    return visits, conflict_counts


def _empty_visits() -> pd.DataFrame:
    """Return the stable event schema when no valid inspections remain."""
    columns = EVENT_KEYS + [
        "dba", "boro", "cuisine_description", "score", "grade", "coords",
        "action", "action_raw", "action_class", "n_violations", "n_critical",
        "conflicting_fields", "has_conflict", "grade_conflict", "score_conflict",
        "action_conflict", "grade_date", "grade_date_conflict", "record_date",
        "n_source_rows", "same_day_ambiguous", "timeline_incomplete_due_same_day",
        "previous_visit_date", "previous_visit_action", "days_since_previous_visit",
        "previous_transition_date", "previous_transition_action", "days_since_previous_transition",
    ]
    return pd.DataFrame(columns=columns)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean citation rows and return event visits plus a compact quality audit."""
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    df, audit = _clean_rows(raw)
    visits, conflicts = _build_visits(df)
    audit.update({
        "cleaned_citation_rows": int(len(df)),
        "inspection_visits": int(len(visits)),
        "events_with_conflicts_by_field": conflicts,
        "event_key": EVENT_KEYS.copy(),
        "missing_camis_rows": int(df["camis"].isna().sum()),
        "same_day_ambiguous_visits": int(visits.get("same_day_ambiguous", pd.Series(dtype=bool)).sum()),
    })
    return df, visits, audit


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide counts safely, leaving undefined zero-denominator rates missing."""
    return numerator.div(denominator.replace(0, np.nan))


def _missingness_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing fields with row denominators and percentages."""
    table = pd.DataFrame({
        "field": rows.columns,
        "n_missing": [int(rows[col].isna().sum()) for col in rows.columns],
        "n_rows": [len(rows)] * len(rows.columns),
    })
    table["pct_missing"] = 100 * _safe_rate(table["n_missing"], table["n_rows"])
    return table.sort_values(["pct_missing", "field"], ascending=[False, True])



def _abc_summary(events: pd.DataFrame, group_field: str) -> pd.DataFrame:
    """Calculate visit, label, and A/B/C denominators for one grouping field."""
    summary = (events.groupby(group_field, dropna=False)
               .agg(n_visits=("inspection_date", "size"), n_labeled=("grade", "count"))
               .reset_index())
    abc = events[events["grade"].astype("string").str.upper().isin(["A", "B", "C"])]
    counts = abc.groupby(group_field, dropna=False).size().rename("n_abc").reset_index()
    summary = summary.merge(counts, on=group_field, how="left")
    summary["n_abc"] = summary["n_abc"].fillna(0).astype(int)
    summary["abc_rate_among_labeled"] = _safe_rate(summary["n_abc"], summary["n_labeled"])
    summary["labeled_coverage"] = _safe_rate(summary["n_labeled"], summary["n_visits"])
    return summary


def _coverage_tables(events: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Build visit coverage, grade availability, scores, borough, and cuisine tables."""
    coverage = (events.groupby(["year", "inspection_type"], dropna=False)
                .agg(n_visits=("inspection_date", "size"),
                     n_with_grade=("grade", "count"),
                     n_grade_conflict=("grade_conflict", "sum"),
                     n_ambiguous_same_day=("same_day_ambiguous", "sum"))
                .reset_index())
    coverage["grade_coverage"] = _safe_rate(coverage["n_with_grade"], coverage["n_visits"])
    grade_availability = (events.groupby(["inspection_type", "grade"], dropna=False)
                          .size().rename("n_visits").reset_index())
    availability = (events.assign(grade_available=events["grade"].notna())
                    .groupby(["inspection_type", "grade_available"], dropna=False)
                    .size().rename("n_visits").reset_index())
    scores = (events.groupby(["year", "inspection_type"], dropna=False)["score"]
              .agg(n="count", mean="mean", median="median", std="std", min="min", max="max")
              .reset_index())
    return (
        coverage, grade_availability, availability, scores,
        _abc_summary(events, "boro"), _abc_summary(events, "cuisine_description"),
    )


def _empty_coverage_tables() -> tuple[pd.DataFrame, ...]:
    """Return empty tables with the same columns as the nonempty summaries."""
    coverage = pd.DataFrame(columns=["year", "inspection_type", "n_visits", "n_with_grade", "n_grade_conflict", "n_ambiguous_same_day", "grade_coverage"])
    grades = pd.DataFrame(columns=["inspection_type", "grade", "n_visits"])
    availability = pd.DataFrame(columns=["inspection_type", "grade_available", "n_visits"])
    scores = pd.DataFrame(columns=["year", "inspection_type", "n", "mean", "median", "std", "min", "max"])
    group_summary = pd.DataFrame(columns=["group", "n_visits", "n_labeled", "n_abc", "abc_rate_among_labeled", "labeled_coverage"])
    return coverage, grades, availability, scores, group_summary.copy(), group_summary.copy()


def _action_tables(rows: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize canonical visit actions and exact source action labels."""
    stats = (events.groupby(["action", "action_class"], dropna=False)
             .agg(n_visits=("inspection_date", "size"),
                  n_with_grade=("grade", "count"), median_score=("score", "median"),
                  median_violations=("n_violations", "median"))
             .reset_index().sort_values("n_visits", ascending=False))
    raw_actions = rows[rows["action"].notna()].copy()
    raw_actions["raw_action_label"] = raw_actions["action"].astype("string").str.strip()
    exact = (raw_actions.groupby("raw_action_label", dropna=False)
             .size().rename("n_citation_rows").reset_index())
    exact["canonical_action"] = exact["raw_action_label"].map(_canonical_action)
    event_counts = (raw_actions.drop_duplicates(EVENT_KEYS + ["raw_action_label"])
                    .groupby("raw_action_label", dropna=False).size()
                    .rename("n_visits").reset_index())
    return stats, exact.merge(event_counts, on="raw_action_label", how="left")



def _citation_frequency(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Count citation code-description pairs once per event and action class."""
    columns = ["action_class", "violation_code", "violation_description", "n_events"]
    if rows.empty or "violation_code" not in rows:
        return pd.DataFrame(columns=columns)
    citations = rows.copy()
    citations["_code"] = citations["violation_code"].astype("string")
    citations["_description"] = citations["violation_description"].astype("string")
    citations = citations[citations["_code"].notna() | citations["_description"].notna()]
    event_action = events[EVENT_KEYS + ["action_class"]].drop_duplicates(EVENT_KEYS)
    citations = citations.merge(event_action, on=EVENT_KEYS, how="left", validate="many_to_one")
    citations = citations.drop_duplicates(EVENT_KEYS + ["_code", "_description", "action_class"])
    return (citations.groupby(["action_class", "_code", "_description"], dropna=False)
            .size().rename("n_events").reset_index()
            .rename(columns={"_code": "violation_code", "_description": "violation_description"})
            .sort_values(["action_class", "n_events"], ascending=[True, False]))


def _timeline_tables(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize prior-visit chronology and retain a reviewable event timeline."""
    columns = ["year", "n_visits", "with_previous_visit", "with_previous_transition", "same_day_ambiguous", "timeline_incomplete_due_same_day"]
    if events.empty:
        return pd.DataFrame(columns=columns), pd.DataFrame()
    summary = (events.groupby("year", dropna=False)
               .agg(n_visits=("inspection_date", "size"),
                    with_previous_visit=("previous_visit_date", "count"),
                    with_previous_transition=("previous_transition_date", "count"),
                    same_day_ambiguous=("same_day_ambiguous", "sum"),
                    timeline_incomplete_due_same_day=("timeline_incomplete_due_same_day", "sum"))
               .reset_index())
    fields = ["camis", "inspection_date", "inspection_type", "action", "action_class",
              "previous_visit_date", "previous_visit_action", "days_since_previous_visit",
              "previous_transition_date", "previous_transition_action",
              "days_since_previous_transition", "same_day_ambiguous",
              "timeline_incomplete_due_same_day"]
    return summary, events[[field for field in fields if field in events.columns]].copy()


def _save_table(frame: pd.DataFrame, outdir: Path, name: str) -> None:
    """Write one analysis table as a CSV file."""
    frame.to_csv(outdir / f"{name}.csv", index=False)


def _plot_visits_by_year(events: pd.DataFrame, outdir: Path) -> None:
    """Save annual inspection visit counts."""
    yearly = events.groupby("year").size().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    yearly.plot(ax=ax, marker="o", color="#315a7d")
    ax.set(title="Inspection visits by year", xlabel="Inspection year", ylabel="Visits")
    fig.tight_layout()
    fig.savefig(outdir / "visits_by_year.png", dpi=160)
    plt.close(fig)


def _plot_grade_counts(events: pd.DataFrame, outdir: Path) -> None:
    """Save grade counts, including missing grade labels."""
    grades = events["grade"].astype("string").str.upper().fillna("Missing")
    grade_order = [grade for grade in ["A", "B", "C", "P", "Z", "N", "Missing"] if grade in set(grades)]
    counts = grades.value_counts().reindex(grade_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    counts.plot(kind="bar", ax=ax, color="#598b73")
    ax.set(title="Recorded grade availability", xlabel="Grade", ylabel="Visits")
    fig.tight_layout()
    fig.savefig(outdir / "grade_counts.png", dpi=160)
    plt.close(fig)



def _plot_score_distribution(events: pd.DataFrame, outdir: Path) -> None:
    """Save score histogram for events with recorded scores."""
    scores = events.loc[events["score"].notna(), "score"]
    if scores.empty:
        return
    bins = min(30, max(8, int(np.sqrt(len(scores)))))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(scores, bins=bins, color="#d28a42", edgecolor="white")
    ax.set(title="Inspection score distribution", xlabel="Score", ylabel="Visits")
    fig.tight_layout()
    fig.savefig(outdir / "score_distribution.png", dpi=160)
    plt.close(fig)


def _plot_visits_by_borough(summary: pd.DataFrame, outdir: Path) -> None:
    """Save borough visit counts using the available borough summary."""
    boroughs = summary.sort_values("n_visits", ascending=False).head(10)
    if boroughs.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(boroughs["boro"].astype("string").fillna("Missing"), boroughs["n_visits"], color="#6c8ea4")
    ax.set(title="Visits by borough", xlabel="Borough", ylabel="Visits")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(outdir / "visits_by_borough.png", dpi=160)
    plt.close(fig)


def _write_charts(events: pd.DataFrame, boroughs: pd.DataFrame, outdir: Path) -> None:
    """Create the visit, grade, score, and borough overview charts."""
    if events.empty:
        return
    _plot_visits_by_year(events, outdir)
    _plot_grade_counts(events, outdir)
    _plot_score_distribution(events, outdir)
    _plot_visits_by_borough(boroughs, outdir)


def _build_findings(rows: pd.DataFrame, events: pd.DataFrame, boroughs: pd.DataFrame, cuisines: pd.DataFrame) -> str:
    """Write concise observed findings with coverage and timeline caveats."""
    total = len(events)
    labeled = int(events["grade"].notna().sum()) if total else 0
    same_day = int(events["same_day_ambiguous"].sum()) if total else 0
    grade_conflicts = int(events["grade_conflict"].sum()) if total else 0
    incomplete = int(events["timeline_incomplete_due_same_day"].sum()) if total else 0
    top_grade = "no recorded grades"
    if labeled:
        top_grade = str(events["grade"].astype("string").str.upper().value_counts().index[0])
    top_borough = "not available"
    if not boroughs.empty:
        row = boroughs.sort_values("n_visits", ascending=False).iloc[0]
        top_borough = f"{row['boro']} ({int(row['n_visits']):,} visits)"
    top_cuisine = "not available"
    if not cuisines.empty:
        row = cuisines.sort_values("n_visits", ascending=False).iloc[0]
        top_cuisine = f"{row['cuisine_description']} ({int(row['n_visits']):,} visits)"
    return "\n".join([
        "Exploratory findings (descriptive; these patterns do not establish causes):",
        f"- The cleaned data contain {len(rows):,} citation rows representing {total:,} inspection events.",
        f"- A grade is recorded for {labeled:,}/{total:,} events ({(labeled / total):.1%} when events exist, otherwise 0.0%); the most common recorded grade is {top_grade}.",
        f"- The most represented borough is {top_borough}; the most represented cuisine group is {top_cuisine}.",
        f"- {same_day:,} events are flagged as same-day ambiguous because multiple event keys occur for one restaurant/date; their within-day ordering is not inferred.",
        f"- {grade_conflicts:,} events have conflicting repeated grade values; their event-level grade is missing and the conflict remains flagged.",
        "- Borough and cuisine summaries include visit and labeled denominators; differences are descriptive and may reflect inspection mix and grade availability.",
        f"- {incomplete:,} visits belong to CAMIS timelines with at least one same-day ambiguous date. Previous visits and observed closure/reopening actions use strictly earlier dates; same-day event order and a complete closure pathway are not inferred.",
    ]) + "\n"



def _prepare_eda_frames(df: pd.DataFrame, visits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy inputs and ensure the year field is available for summaries."""
    rows = df.copy()
    events = visits.copy()
    if not rows.empty and "inspection_date" in rows:
        rows["year"] = pd.to_datetime(rows["inspection_date"], errors="coerce").dt.year
    if not events.empty and "year" not in events:
        events["year"] = pd.to_datetime(events["inspection_date"], errors="coerce").dt.year
    return rows, events


def _write_tables(tables: dict[str, pd.DataFrame], outdir: Path) -> None:
    """Save every EDA output table under its stable output name."""
    for name, table in tables.items():
        _save_table(table, outdir, name)


def run_eda(df: pd.DataFrame, visits: pd.DataFrame, outdir: str | Path) -> dict[str, pd.DataFrame]:
    """Write EDA tables, charts, and descriptive findings into an output folder."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows, events = _prepare_eda_frames(df, visits)
    missingness = _missingness_table(rows)
    if events.empty:
        coverage = _empty_coverage_tables()
        action_stats = pd.DataFrame(columns=["action", "action_class", "n_visits"])
        exact_actions = pd.DataFrame(columns=["raw_action_label", "n_citation_rows", "canonical_action", "n_visits"])
    else:
        coverage = _coverage_tables(events)
        action_stats, exact_actions = _action_tables(rows, events)
    citation_freq = _citation_frequency(rows, events)
    timeline, timeline_events = _timeline_tables(events)
    tables = {
        "missingness": missingness,
        "coverage_by_year_type": coverage[0],
        "grade_availability_by_type": coverage[1],
        "grade_coverage_by_type": coverage[2],
        "scores_summary": coverage[3],
        "borough_summary": coverage[4],
        "cuisine_summary": coverage[5],
        "action_stats": action_stats,
        "action_exact_stats": exact_actions,
        "violation_frequency_by_action_class": citation_freq,
        "timeline_summary": timeline,
        "timeline_events": timeline_events,
    }
    _write_tables(tables, out)
    _write_charts(events, coverage[4], out)
    (out / "findings.txt").write_text(
        _build_findings(rows, events, coverage[4], coverage[5]), encoding="utf-8"
    )
    return tables

