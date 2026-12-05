#!/usr/bin/env python3
"""Streaming EDA: aggregate queries only, nothing written to disk but this JSON.

Every query is a Socrata SoQL aggregate; no row-level data is retained.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://data.cityofnewyork.us/resource"
OUT = Path(__file__).resolve().parent.parent / "reports" / "eda-streaming.json"


def q(ds, select, where=None, group=None, order=None, limit=None, tries=6):
    p = {"$select": select}
    if where:
        p["$where"] = where
    if group:
        p["$group"] = group
    if order:
        p["$order"] = order
    if limit:
        p["$limit"] = str(limit)
    url = f"{BASE}/{ds}.json?" + urllib.parse.urlencode(p)
    for n in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            if n == tries - 1:
                return {"error": str(e)}
            time.sleep(2 * (n + 1))


res = {}

res["core_summary"] = q("43nn-pn8j", "count(*) as n,min(inspection_date) as min_d,max(inspection_date) as max_d",
                        where="inspection_date > '1900-01-01T00:00:00'")
res["core_grade"] = q("43nn-pn8j", "grade,count(*) as n", group="grade", order="n desc")
res["core_type_top"] = q("43nn-pn8j", "inspection_type,count(*) as n", group="inspection_type",
                         order="n desc", limit=12)
res["core_geo_valid"] = q("43nn-pn8j", "count(*) as n",
                          where="latitude is not null AND longitude is not null AND inspection_date > '1900-01-01T00:00:00'")
res["core_bc_by_year"] = q(
    "43nn-pn8j",
    "date_trunc_y(inspection_date) as yr,count(*) as n,"
    "sum(case(grade='B',1,true,0)) as b,sum(case(grade='C',1,true,0)) as c",
    where="inspection_type='Cycle Inspection / Re-inspection' AND grade in('A','B','C') "
          "AND inspection_date > '2014-12-31T00:00:00'",
    group="date_trunc_y(inspection_date)", order="date_trunc_y(inspection_date)")
res["core_initial_ge14"] = q(
    "43nn-pn8j", "count(*) as n",
    where="inspection_type='Cycle Inspection / Initial Inspection' AND score >= 14 "
          "AND inspection_date > '2014-12-31T00:00:00'")

res["311_total"] = q("erm2-nwe9", "count(*) as n", where="created_date >= '2020-01-01T00:00:00'")
res["311_with_bbl"] = q("erm2-nwe9", "count(*) as n",
                        where="created_date >= '2020-01-01T00:00:00' AND bbl is not null")
res["311_food_rodent"] = q("erm2-nwe9", "complaint_type,count(*) as n",
                           where="complaint_type in('Food Establishment','Food Poisoning','Rodent',"
                                 "'Unsanitary Animal Pvt Property') AND created_date >= '2020-01-01T00:00:00'",
                           group="complaint_type", order="n desc")
res["311_food_rodent_bbl"] = q("erm2-nwe9", "count(*) as n",
                               where="complaint_type in('Food Establishment','Food Poisoning','Rodent',"
                                     "'Unsanitary Animal Pvt Property') AND bbl is not null "
                                     "AND created_date >= '2020-01-01T00:00:00'")

res["rodent_summary"] = q("p937-wjvj", "count(*) as n,min(inspection_date) as min_d,max(inspection_date) as max_d")
res["rodent_result"] = q("p937-wjvj", "result,count(*) as n", group="result", order="n desc", limit=10)
res["pluto_summary"] = q("64uk-42ks", "count(*) as n,count(bbl) as with_bbl,"
                                      "count(latitude) as with_lat")
res["dob_summary"] = q("3h2n-5cm9", "count(*) as n,min(issue_date) as min_d,max(issue_date) as max_d")

OUT.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
