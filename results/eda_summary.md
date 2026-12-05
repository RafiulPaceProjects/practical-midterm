# EDA results — 43nn-pn8j (ran on Colab, 2026-12-05)

Source: `notebooks/01_EDA.ipynb` (19 cells), run on Colab CPU VM.

| Stat | Value |
|---|---|
| Citation rows (total) | 294,754 |
| Placeholder rows (1900-01-01) | 4,150 |
| Date range | 1900-01-01 → 2026-12-02 |
| Unique CAMIS | 31,526 |
| Boroughs | 6 (incl. `0`) |
| Top cuisine | American |
| Cycle re-inspection rows | 56,600 |
| Graded cycle re-inspections | 16,124 |
| **B/C base rate (graded)** | **0.320** (0.318 full-precision) |

B/C rate by year (graded cycle re-inspections): 2023 0.327 · 2024 0.333 ·
2025 0.357 · 2026 0.248.

Top violation codes: 10F (41,119), 08A, 06C, 10B, 02G, 06D.

Repeat visits: 12,213 establishments, mean 1.41 visits, 4,156 (34%) have >1
visit — the prior-history signal exists but is shallow.

Figure saved on the VM: `figures/bc_rate_by_year.png`.
