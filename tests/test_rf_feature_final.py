"""Tests for the RF-003 final evaluation on reserved weeks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from food_demand.modeling.experiment_manifest import validate_report
from food_demand.modeling.rf_feature_final import (
    load_adopted_variant,
    run_final_evaluation,
)


def make_df(last_week: int = 145) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    rows = []

    for center, center_type, city in ((1, "TYPE_A", 590), (2, "TYPE_B", 600)):
        for meal, category, cuisine in ((1, "Beverages", "Thai"), (2, "Pizza", "Italian")):
            for week in range(1, last_week + 1):
                base = 100.0 + 10 * meal
                rows.append(
                    {
                        "center_id": center,
                        "meal_id": meal,
                        "week": week,
                        "num_orders": int(100 + rng.integers(0, 50)),
                        "checkout_price": base - (week % 5),
                        "base_price": base,
                        "emailer_for_promotion": int(week % 7 == 0),
                        "homepage_featured": int(week % 9 == 0),
                        "category": category,
                        "cuisine": cuisine,
                        "center_type": center_type,
                        "city_code": city,
                        "region_code": 56,
                        "op_area": 3.5 + center,
                    }
                )

    return pd.DataFrame(rows)


class TestFeatureFinalEvaluation(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.summary = self.root / "summary.json"
        self.output = self.root / "final.json"

    def _write_summary(self, variant="RF-003-2", adopt=True):
        self.summary.write_text(
            json.dumps(
                {
                    "selected_variant": variant,
                    "adopt_selected": adopt,
                    "decision_reason": "test",
                }
            ),
            encoding="utf-8",
        )

    def _run(self, **kwargs):
        return run_final_evaluation(
            make_df(),
            summary_path=self.summary,
            output_path=self.output,
            baseline_path=self.root / "none_a.json",
            rf001_path=self.root / "none_b.json",
            rf002_path=self.root / "none_c.json",
            sample_size=300,
            **kwargs,
        )

    def test_not_adopted_variant_is_refused(self):
        self._write_summary(adopt=False)

        with self.assertRaises(ValueError):
            load_adopted_variant(self.summary)

        with self.assertRaises(ValueError):
            self._run()

        self.assertFalse(self.output.exists())

    def test_selected_variant_trained_on_reserved_window(self):
        self._write_summary("RF-003-2")
        report = self._run()
        saved = json.loads(self.output.read_text())

        self.assertEqual(saved["experiment_id"], "RF-003-2-FINAL")
        self.assertEqual(saved["variant"], "RF-003-2")
        self.assertEqual(saved["feature_count"], 17)
        self.assertEqual(saved["train_end_week"], 135)
        self.assertEqual(saved["validation_start_week"], 136)
        self.assertEqual(saved["validation_end_week"], 145)
        validate_report(saved)
        self.assertEqual(report["comparison"], {})

    def test_reference_models_are_compared_when_available(self):
        self._write_summary("RF-003-1")
        reference = {"metrics": {"mae": 100.0, "rmse": 150.0, "rmsle": 0.7}}
        (self.root / "none_c.json").write_text(json.dumps(reference))

        report = self._run()

        self.assertEqual(list(report["comparison"]), ["RF-002-C"])

    def test_final_results_never_overwritten(self):
        self._write_summary()
        self.output.write_text("{}", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            self._run()

        self.assertEqual(self.output.read_text(), "{}")


if __name__ == "__main__":
    unittest.main()