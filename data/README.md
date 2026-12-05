# data/ — policy for this workspace

**No Tier-1 database is retained on this machine.** The user's disk has no room
for raw snapshots (core alone is 270 MB; rodent passed 845 MB before the pull
was stopped; 311 is 23.4M rows).

What exists here:

- `source-cards/` — one card per Tier-1 dataset: ID, live verification, exact
  planned query, join key, cutoff rule, banned fields, known gaps.
- `pull_manifest.json` — machine record for the one completed pull (core).

What does **not** exist here: raw `.jsonl`/`.csv` files. They were pulled,
counted and hashed, then deleted (2026-12-05). Any future analysis must re-pull
into an external volume; the source cards carry the query to reproduce it.

Evidence for the completed core pull:
- rows 290,604 · SHA-256 `53708fdb4eb9a61f383804414abc94559f0374dd3daa6b1a15c26cf337673346`
- max `inspection_date` 2026-12-02 · 27,376 unique CAMIS
- total dataset 294,754 − 4,150 rows dated 1900-01-01 = 290,604 (exact)

<!-- No card, no source (C-07). A pull without date+query+hash+count does not exist (G-005). -->
