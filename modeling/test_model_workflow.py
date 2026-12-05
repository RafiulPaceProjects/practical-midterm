import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .model_workflow import build_features, predict_preinspection, train_one_model
except ImportError:
    from model_workflow import build_features, predict_preinspection, train_one_model


class FeatureLeakageTests(unittest.TestCase):
    def test_history_is_prior_date_only_and_scoped_to_restaurant(self):
        visits = pd.DataFrame({
            "camis": ["1", "1", "1", "1", "2"],
            "inspection_date": ["2024-01-01", "2024-02-01", "2024-02-01", "2024-03-01", "2024-03-01"],
            "inspection_type": ["Cycle"] * 5,
            "score": [5, 90, 91, 12, 3],
            "grade": ["A", "C", "C", "A", "A"],
        })
        got = build_features(visits)
        # Two February visits exclude each other; each sees only Jan.
        feb = got.loc[got.inspection_date.eq(pd.Timestamp("2024-02-01"))]
        self.assertEqual(feb.prior_visit_count.tolist(), [1.0, 1.0])
        self.assertTrue(feb.days_since_prior.eq(31).all())
        march_restaurant_1 = got.loc[(got.camis == "1") & got.inspection_date.eq(pd.Timestamp("2024-03-01"))].iloc[0]
        self.assertEqual(march_restaurant_1.prior_visit_count, 3.0)
        # Separate restaurant begins cold; bad current-outcome fields do not alter history.
        restaurant_2 = got.loc[got.camis == "2"].iloc[0]
        self.assertEqual(restaurant_2.prior_visit_count, 0.0)
        self.assertEqual(restaurant_2.has_history, 0.0)
        mutated = visits.copy()
        mutated["score"] = 999999
        mutated["grade"] = "C"
        got_mutated = build_features(mutated)
        np.testing.assert_equal(got.prior_visit_count.to_numpy(), got_mutated.prior_visit_count.to_numpy())
        np.testing.assert_equal(got.days_since_prior.to_numpy(), got_mutated.days_since_prior.to_numpy())

    def test_future_rows_same_day_and_invalid_coordinates(self):
        visits = pd.DataFrame({
            "camis": ["x", "x", "x"],
            "inspection_date": ["2024-01-01", "2024-01-01", "2025-01-01"],
            "latitude": [40.7, 999, 40.8], "longitude": [-73.9, -73.8, "bad"],
        })
        got = build_features(visits)
        self.assertEqual(got.prior_visit_count.tolist(), [0.0, 0.0, 2.0])
        self.assertTrue(np.isnan(got.loc[1, "latitude"]))
        self.assertTrue(np.isnan(got.loc[2, "longitude"]))



class ModelPersistenceTests(unittest.TestCase):
    def test_fit_reload_and_inference_parity(self):
        rows = []
        for year in range(2019, 2026):
            for restaurant in range(12):
                day = pd.Timestamp(year=year, month=1 + (restaurant % 10), day=10)
                grade = "B" if (restaurant + year) % 3 == 0 else "A"
                rows.append({
                    "camis": str(restaurant), "inspection_date": day,
                    "grade_date": day + pd.Timedelta(days=5), "grade": grade,
                    "grade_conflict": False,
                    "inspection_type": "Cycle Inspection / Re-inspection",
                    "boro": "Manhattan" if restaurant % 2 else "Queens",
                    "cuisine_description": "Cafe" if restaurant % 2 else "Thai",
                    "latitude": 40.7 + restaurant / 100, "longitude": -73.9,
                })
        visits = pd.DataFrame(rows)
        features = build_features(visits)
        with tempfile.TemporaryDirectory() as tmp:
            fitted = train_one_model(features, tmp)
            context = {
                "camis": "0", "inspection_date": "2026-02-10",
                "inspection_type": "Cycle Inspection / Re-inspection", "boro": "Manhattan",
                "cuisine_description": "Cafe", "latitude": 40.7, "longitude": -73.9,
            }
            history = visits.loc[visits.camis.eq("0")]
            pred1 = predict_preinspection(fitted, context, history)
            pred2 = predict_preinspection(Path(tmp) / "restaurant_inspection_logistic.joblib", context, history)
            self.assertAlmostEqual(pred1["probability_bc"], pred2["probability_bc"], places=12)
            self.assertTrue(0 <= pred1["probability_bc"] <= 1)
            cold = dict(context, camis="never_seen", cuisine_description="Unseen cuisine", boro="Unseen borough")
            cold_pred = predict_preinspection(fitted, cold, visits)
            self.assertEqual(cold_pred["features"]["prior_visit_count"], 0)
            self.assertTrue(0 <= cold_pred["probability_bc"] <= 1)
            with self.assertRaises(ValueError):
                predict_preinspection(fitted, dict(context, inspection_type="Cycle Inspection / Initial Inspection"), history)
            with self.assertRaises(ValueError):
                predict_preinspection(fitted, dict(context, inspection_type="Cycle Inspection / Reopening Inspection"), history)
            with self.assertRaises(ValueError):
                predict_preinspection(fitted, dict(context, inspection_type="Administrative Miscellaneous / Re-inspection"), history)
            # Case and repeated whitespace normalize to the fixed target type.
            normalized_context = dict(context, inspection_type="  CYCLE   INSPECTION / RE-INSPECTION  ")
            normalized_prediction = predict_preinspection(fitted, normalized_context, history)
            self.assertAlmostEqual(pred1["probability_bc"], normalized_prediction["probability_bc"], places=12)
            self.assertIn("constant", fitted["metadata"]["feature_audit"]["inspection_type"])



class ModelCohortTests(unittest.TestCase):
    def test_label_dates_and_cohort_boundaries(self):
        from model_workflow import _cohort_audit, _eligible_rows
        visits = pd.DataFrame({
            "camis": ["a", "b", "c", "d", "e", "f"],
            "inspection_date": pd.to_datetime([
                "2023-12-20", "2023-12-20", "2024-02-01", "2024-02-01", "2024-02-01", "2024-02-01"
            ]),
            "grade_date": pd.to_datetime([
                "2024-01-05", "2023-12-22", "2024-01-01", "2024-02-03", "2024-02-03", "2024-02-03"
            ]),
            "grade": ["A", "B", "A", "B", "A", "B"],
            "inspection_type": [
                "  CYCLE   INSPECTION / RE-INSPECTION  ",
                "Cycle Inspection / Re-inspection",
                "Cycle Inspection / Re-inspection",
                None,
                "Cycle Inspection / Reopening Inspection",
                "Cycle Inspection / Initial Inspection",
            ],
            "grade_conflict": [False] * 6,
        })
        eligible = _eligible_rows(build_features(visits))
        self.assertEqual(set(eligible.camis), {"a", "b"})
        audit = _cohort_audit(build_features(visits)).set_index("split")
        self.assertEqual(audit.loc["train", "late_label_exclusions"], 1)
        self.assertEqual(audit.loc["validation", "excluded_missing_inspection_type"], 1)
        self.assertEqual(audit.loc["validation", "excluded_outside_cycle_reinspection"], 2)
        excluded = audit.loc["validation", [
            "eligible_labeled_rows", "late_label_exclusions", "excluded_invalid_id",
            "excluded_invalid_inspection_date", "excluded_missing_inspection_type",
            "excluded_outside_cycle_reinspection", "excluded_non_ABC_grade",
            "excluded_grade_conflict", "excluded_missing_or_invalid_grade_date",
        ]].sum()
        self.assertEqual(excluded, audit.loc["validation", "inspection_rows"])


if __name__ == "__main__":
    unittest.main()

