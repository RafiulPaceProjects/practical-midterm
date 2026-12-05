# Setup Report — Restaurant Grade Predictor v2

**Date:** 2026-12-05 · **By:** Atlas (Direction) · **Status:** setup executed
through Step 4; **Gate 0 pending**. No department beyond Direction, R&D and QA
is active; no model was trained; no feature was built.

Project root: `restaurant-grade-predictor-v2/`

---

## 1. Step 1 — prior work (evidence)

| Item | Result |
|---|---|
| Requested repo | `https://github.com/RafiulPaceProjects/PPT-MIDTERM`, branch `main`, commit `b2d68d4980e199e4fc711ca07a1beb5950a09484`, 2026-12-03 |
| What it actually is | **different project** — CS 668 LAYA / multimodal misinformation. Zero restaurant/CAMIS/DOHMH content. Not v1. |
| Real v1 found | `reference/v1-midterm/CS667_Fall2026_Midterm_RafiulHaider_ShadmanRahman_RestaurantInspections.ipynb` (also `reference/CS667_...ipynb`) |
| v1 notebook sha256 | `0c10bb3d85e34dc260efc1eea8acf6450d45817464f367e20e3081fda5bdc2d2` (12.1 MB, 244 cells) |
| v1 deck | `reference/Before_the_Next_Inspection.pptx`, sha256 `0013c051...725185` |
| Harness² | `reference/harness2`, commit `6868817`, 2026-11-02 — working-method reference only |

Local folders named `cs667-midterm` and `Documents/Midterm Shadman` do not
exist; `~/.Trash/Midterm Shadman` is empty. v1 came from the notebook above.

## 2. Department mapping (recorded, not activated)

| Department | Verdict | Scope for this use case |
|---|---|---|
| Direction | ACTIVATE AS-IS | Atlas + Mira |
| R&D | ACTIVATE AS-IS | information requirements, source registration |
| QA | ACTIVATE AS-IS | checks, lint, leakage audit |
| Literature | ADAPT (dormant until called) | inspection/grading literature |
| Sources → **Data Sources** | ADAPT | Socrata snapshots + source cards |
| Engineering → **Data Engineering** | ADAPT | joins, BBL construction, as-of builds |
| Production → **Features** | ADAPT | leak-free feature build |
| Production → **Modeling** | ADAPT | separate chain link, separate folder |
| Evaluation | ADAPT | precision@k, lift, fairness slices |
| Interpretation → **Explainability** | ADAPT | reasons for ranked premises |
| Interface → **App** | ADAPT | ranked inspection list tester |
| Deliverables | ADAPT | notebook, report, slides |
| New | none | — |

Chain shape unchanged; dormant links are bridged by the COO, never skipped.

## 3. Data inventory

| Dataset | Status | Rows | SHA-256 | Join |
|---|---|---|---|---|
| 43nn-pn8j DOHMH | pulled, hashed, **deleted** (no disk space) | 290,604 (294,754 total − 4,150 @1900-01-01) | `53708fdb4eb9a61f383804414abc94559f0374dd3daa6b1a15c26cf337673346` | camis |
| erm2-nwe9 311 | live-verified, **not pulled** (23,377,985 rows) | n/a | n/a | bbl |
| p937-wjvj rodent | live-verified; pull stopped at 1.35M rows | >1.35M | n/a | bbl (boro+block+lot) |
| 64uk-42ks PLUTO | live-verified | 858,312 | n/a | bbl (approx. geo-match from core) |
| 3h2n-5cm9 DOB | live-verified; `count(*)` API error | unknown | n/a | bin / bbl |

Cards: `data/source-cards/*.md`. Manifest: `data/pull_manifest.json`.
Raw files intentionally not retained — see `data/README.md`.

## 4. Tests T1–T7

| Test | Result | Evidence |
|---|---|---|
| **T1 Source liveness** | **PASS** | All five Tier-1 IDs resolved on 2026-12-05: core 294,754; 311 23,377,985; PLUTO 858,312; rodent and DOB returned sample rows. 311 intermittently returned `service-unavailable` on heavy queries. |
| **T2 Snapshot drift** | **PASS** | Live total **294,754 = reference 294,754**, delta **0**. Excluding `inspection_date = 1900-01-01` (4,150 rows) gives the pulled 290,604. Max `inspection_date` = **2026-12-02**. |
| **T3 Join coverage** | **BLOCKED** | Requires PLUTO + 311 snapshots, which cannot be stored here. Not run; **not** reported as pass. Rule stands: PLUTO match < 90% = FAIL. |
| **T4 Leakage smoke** | **PASS** | `scripts/leakage_smoke_test.py`: banned=18, planned=29, overlap=0, exit 0. Covers target score/grade/date, same-visit violation text, adjudication, and post-moment fields including the between-inspections 311 complaint. |
| **T5 Notebook reproduction** | **FAIL vs canonical** | Saved outputs give threshold **0.07**, recall **100%**, precision **31.8%**, ROC-AUC **0.582**, AP **0.378**, n=8,603, base **0.318**. The canonical 0.629 / 0.872 / 0.344 / 0.548 are **not in the notebook**. See DIR-000 §5. |
| **T6 Company lint** | **FAIL** | No `Makefile`, lint config, or linter suite exists in the package (AGENTS.md says so; `find` found none). Nothing to run; not reported as passing. |
| **T7 General log** | **PASS** | Table below; every entry converted or marked dormant. |

## 5. General-log application

| Entry | Verdict | Lands in |
|---|---|---|
| G-001 metric without base rate | APPLIES | DIR-000 §2; report template requires metric + base + lift on one line |
| G-002 threshold headline | APPLIES | DIR-000 §2 primary metric = precision@k; threshold fit on train/val only |
| G-003 complexity over information | APPLIES | Features SOP: single-input + dummy/logistic baselines recorded first |
| G-004 outcome revised later | APPLIES | source cards "Outcome finality"; grades/statuses used as-of only |
| G-005 source changed in place | APPLIES | source-card 4 fields + `data/pull_manifest.json`; raw retention waived by user (documented gap) |
| G-006 inputs from the event | APPLIES | banned list + `scripts/leakage_smoke_test.py` (LEAK001, blocking) |
| G-007 summary trusted | APPLIES | R&D rule: every claim traces to notebook cell / dataset field |
| G-008 subgroup rate as overall | APPLIES | population label "owed after initial ≥ 14" required next to every rate |
| G-009 unlogged work | APPLIES | Gate check: every number points to a logged run/file |
| G-010 same question twice | APPLIES | vault-first; Q&A filed same day (R&D + QA) |

No entry is dormant for this use case.

## 6. Blockers before Gate 1

1. **Gate 0 signature** (DIR-000).
2. **Canonical-number ruling** — notebook vs prompt (DIR-000 §5).
3. **T3 not run** — needs an external volume for PLUTO/311 snapshots.
4. **T6 not run** — package has no linters; creating them is Step 7 work after approval.
5. **Missing company structure doc** — the DRAFT problem statement referenced in
   Step 2 was not found on disk; DIR-000 restates from the prompt instead.

## 7. Honest limits

- The v1 notebook is a retrospective baseline whose own text calls it a "weak
  retrospective baseline" and warns the test period was already seen.
- No number here is a v2 result; this is setup only.
