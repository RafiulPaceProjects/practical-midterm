#!/usr/bin/env python3
"""Pull Tier-1 Socrata snapshots to data/raw, one JSON object per line.

Records exact request, pull time, row count and SHA-256 in data/pull_manifest.json.
No source card is written here; counts/hashes feed the cards.
"""
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://data.cityofnewyork.us/resource"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PAGE = 50000

SOURCES = {
    "43nn-pn8j": {
        "select": "*",
        "where": "inspection_date > '1900-01-01T00:00:00'",
        "order": "camis,inspection_date",
    },
    "p937-wjvj": {"select": "*", "where": "1=1", "order": ":id"},
    "64uk-42ks": {
        "select": "bbl,block,lot,borough,address,latitude,longitude,landuse,"
                  "numfloors,yearbuilt,bldgarea,unitsres,unitstotal,lotarea,cd",
        "where": "1=1",
        "order": "bbl",
    },
    "3h2n-5cm9": {
        "select": "isn_dob_bis_viol,boro,block,lot,bin,issue_date,"
                  "violation_type_code,violation_number,violation_category,"
                  "violation_type,disposition_date,disposition_comments,description",
        "where": "issue_date >= '20150101'",
        "order": ":id",
    },
    "erm2-nwe9": {
        "select": "unique_key,created_date,closed_date,agency,complaint_type,"
                  "descriptor,bbl,bin,incident_zip,latitude,longitude,status,"
                  "resolution_description",
        "where": "complaint_type in('Food Establishment','Food Poisoning',"
                 "'Rodent','Unsanitary Animal Pvt Property') "
                 "AND created_date >= '2020-01-01T00:00:00'",
        "order": ":id",
    },
}


def fetch(url, tries=5):
    for n in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - retry any transport/5xx failure
            if n == tries - 1:
                raise
            time.sleep(2 * (n + 1))
            print(f"  retry {n + 1}: {e}", flush=True)


def pull(ds, spec):
    out = RAW / f"{ds}.jsonl"
    offset, total = 0, 0
    with out.open("w") as fh:
        while True:
            params = {
                "$select": spec["select"],
                "$where": spec["where"],
                "$order": spec["order"],
                "$limit": PAGE,
                "$offset": offset,
            }
            url = f"{BASE}/{ds}.json?" + urllib.parse.urlencode(params)
            rows = fetch(url)
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            total += len(rows)
            print(f"{ds}: {total} rows", flush=True)
            if len(rows) < PAGE:
                break
            offset += PAGE
    return out, total


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(only=None):
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / "pull_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for ds, spec in SOURCES.items():
        if only and ds not in only:
            continue
        started = datetime.now(timezone.utc).isoformat()
        print(f"== {ds} ==", flush=True)
        path, n = pull(ds, spec)
        manifest[ds] = {
            "pulled_at_utc": started,
            "request": {
                "endpoint": f"{BASE}/{ds}.json",
                "select": spec["select"],
                "where": spec["where"],
                "order": spec["order"],
                "page_limit": PAGE,
            },
            "rows": n,
            "sha256": sha256(path),
            "file": str(path.relative_to(ROOT)),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
