# Source Card — DOHMH Restaurant Inspections (43nn-pn8j)
- **What it is:** one row per violation cited at a restaurant inspection · **Owner dept:** Data Sources
- **Access:** Socrata JSON, `https://data.cityofnewyork.us/resource/43nn-pn8j.json`
- **Verified live:** 2026-12-05 by Atlas — metadata + full sample pull (290,604 rows returned)
- **Snapshot:** date 2026-12-05T21:14:48Z · query `$select=*&$where=inspection_date > '1900-01-01T00:00:00'&$order=camis,inspection_date` · SHA-256 `53708fdb4eb9a61f383804414abc94559f0374dd3daa6b1a15c26cf337673346` · 290,604 rows
- **Join / link key:** `camis` (27,376 unique CAMIS in the pull). No BBL in source; BBL assigned via PLUTO spatial match.
- **Coverage / cadence:** inspection dates through **2026-12-02**; city revises the file in place, daily.
- **Outcome finality (G-004):** grade and grade_date are not final at inspection time — appeals, re-grades and later corrections change them. Only the as-of form at the prediction moment may be used.
- **Features/uses it enables:** initial-visit score/violation record, strictly-prior visit history, cuisine/boro context. Each feature needs its own timestamp proof.
- **Banned-list check:** target-visit SCORE, GRADE, GRADE DATE, ACTION, violation text of the target visit — banned (LEAK001). Signed: Atlas.
- **Known gaps (named, not hidden):** raw file **not retained locally** (no disk space); hashes/counts above are after-the-fact records of a completed pull. Reference 294,754 total rows − 4,150 rows dated 1900-01-01 = 290,604, exact match.

<!-- No card, no source. A pull without date+query+hash+count does not exist (G-005). -->
