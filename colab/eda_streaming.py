"""Streaming EDA on Colab: Socrata aggregates + join coverage. Nothing stored locally.

Prints one JSON object. Runs on the Colab VM; no row-level data leaves it.
"""
import json
import math
import time
import urllib.parse
import urllib.request

BASE = "https://data.cityofnewyork.us/resource"


def q(ds, select, where=None, group=None, order=None, limit=None, tries=6):
    p = {"$select": select}
    for k, v in (("$where", where), ("$group", group), ("$order", order), ("$limit", limit)):
        if v:
            p[k] = str(v)
    url = f"{BASE}/{ds}.json?" + urllib.parse.urlencode(p)
    for n in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:
            if n == tries - 1:
                return {"error": str(e)}
            time.sleep(2 * (n + 1))


def pull(ds, select, where=None, order=":id", cap=None):
    out, off = [], 0
    while True:
        rows = q(ds, select, where=where, order=order, limit=50000) if off == 0 else None
        if rows is None:
            p = {"$select": select, "$order": order, "$limit": "50000", "$offset": str(off)}
            if where:
                p["$where"] = where
            url = f"{BASE}/{ds}.json?" + urllib.parse.urlencode(p)
            rows = json.loads(urllib.request.urlopen(url, timeout=120).read())
        if isinstance(rows, dict):
            break
        out.extend(rows)
        off += len(rows)
        if len(rows) < 50000 or (cap and off >= cap):
            break
    return out


res = {}
res["core"] = q("43nn-pn8j", "count(*) as n,min(inspection_date) as min_d,max(inspection_date) as max_d",
                where="inspection_date > '1900-01-01T00:00:00'")
res["core_grade"] = q("43nn-pn8j", "grade,count(*) as n", group="grade", order="n desc")
res["core_type_top"] = q("43nn-pn8j", "inspection_type,count(*) as n", group="inspection_type",
                         order="n desc", limit=8)
res["core_geo"] = q("43nn-pn8j", "count(*) as n",
                    where="latitude is not null AND longitude is not null "
                          "AND inspection_date > '1900-01-01T00:00:00'")
res["bc_by_year"] = q("43nn-pn8j", "date_trunc_y(inspection_date) as yr,grade,count(*) as n",
                      where="inspection_type='Cycle Inspection / Re-inspection' "
                            "AND grade in('A','B','C') AND inspection_date > '2014-12-31T00:00:00'",
                      group="date_trunc_y(inspection_date),grade", order="date_trunc_y(inspection_date)")
res["initial_ge14"] = q("43nn-pn8j", "count(*) as n",
                        where="inspection_type='Cycle Inspection / Initial Inspection' AND score >= 14 "
                              "AND inspection_date > '2014-12-31T00:00:00'")
res["311_all"] = q("erm2-nwe9", "count(*) as n", where="created_date >= '2020-01-01T00:00:00'")
res["311_bbl"] = q("erm2-nwe9", "count(*) as n",
                   where="created_date >= '2020-01-01T00:00:00' AND bbl is not null")
res["311_food_rodent"] = q("erm2-nwe9", "complaint_type,count(*) as n",
                           where="complaint_type in('Food Establishment','Food Poisoning','Rodent',"
                                 "'Unsanitary Animal Pvt Property') AND created_date >= '2020-01-01T00:00:00'",
                           group="complaint_type", order="n desc")
res["rodent"] = q("p937-wjvj", "count(*) as n,min(inspection_date) as min_d,max(inspection_date) as max_d")
res["rodent_result"] = q("p937-wjvj", "result,count(*) as n", group="result", order="n desc", limit=8)
res["pluto"] = q("64uk-42ks", "count(*) as n,count(bbl) as with_bbl,count(latitude) as with_lat")
res["dob"] = q("3h2n-5cm9", "count(*) as n,min(issue_date) as min_d,max(issue_date) as max_d")

# --- join coverage: core sample -> PLUTO nearest centroid (50 m) -> 311 bbl set ---
try:
    from scipy.spatial import cKDTree
    import numpy as np
except Exception as e:
    res["coverage"] = {"error": f"scipy missing: {e}"}
else:
    pluto = pull("64uk-42ks", "bbl,latitude,longitude",
                 where="latitude is not null AND longitude is not null", order="bbl")
    pts, bbls = [], []
    for r in pluto:
        try:
            pts.append((float(r["latitude"]), float(r["longitude"])))
            bbls.append(str(r["bbl"]))
        except Exception:
            continue
    res["pluto_usable"] = len(pts)
    tree = cKDTree(np.array(pts))

    core = pull("43nn-pn8j", "camis,latitude,longitude",
                where="latitude is not null AND longitude is not null "
                      "AND inspection_date > '1900-01-01T00:00:00'",
                order="camis", cap=5000)
    res["core_sample"] = len(core)

    # ~50 m in degrees (NYC latitude)
    tol = 50.0 / 111_320.0
    dist, idx = tree.query(np.array([(float(r["latitude"]), float(r["longitude"])) for r in core]), k=1)
    matched = dist <= tol
    res["core_pluto_match_rate"] = round(float(matched.mean()), 4)
    core_bbl = {bbls[i] for i, m in zip(idx, matched) if m}

    sr = pull("erm2-nwe9", "bbl",
              where="bbl is not null AND created_date >= '2020-01-01T00:00:00' "
                    "AND complaint_type in('Food Establishment','Food Poisoning','Rodent',"
                    "'Unsanitary Animal Pvt Property')",
              order=":id", cap=200000)
    sr_bbl = {str(r["bbl"]) for r in sr if r.get("bbl")}
    res["311_bbl_rows_pulled"] = len(sr)
    res["311_distinct_bbl"] = len(sr_bbl)
    res["core_bbl_in_311_rate"] = round(len(core_bbl & sr_bbl) / max(len(core_bbl), 1), 4)

print("EDA_JSON_BEGIN")
print(json.dumps(res, indent=2, default=str))
print("EDA_JSON_END")
