"""Automated M5 dashboard parity & filter-safe fixed-cost allocation tests."""

from __future__ import annotations

import json
import unittest
import pandas as pd

from src.config import ORDERS_CLEAN_PATH, OUTPUTS_DIR, STORE_NIGHTS_PATH, USERS_EXPERIMENT_PATH
from src.metrics import compute_core_kpis
from src.ask_data import answer_question


class TestM5DashboardParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orders = pd.read_parquet(ORDERS_CLEAN_PATH)
        cls.users = pd.read_parquet(USERS_EXPERIMENT_PATH)
        cls.sn = pd.read_parquet(STORE_NIGHTS_PATH)
        cls.post = cls.orders[cls.orders["is_post_launch"]]

    def test_slice_1_all_post_launch_night(self) -> None:
        sl = self.post[self.post["is_night"]]
        k = compute_core_kpis(sl, self.users, include_zero_order_denom=True)
        self.assertEqual(k["orders"], 29343)
        self.assertAlmostEqual(k["fully_loaded_cm_per_order"], -21.52, places=1)
        self.assertAlmostEqual(k["orders_per_assigned_user"], 29343 / 42000, places=6)

    def test_slice_2_bengaluru_week_12(self) -> None:
        sl = self.post[(self.post["city"] == "Bengaluru") & (self.post["week_num"] == 12)]
        k = compute_core_kpis(sl)
        self.assertEqual(k["orders"], len(sl))
        self.assertAlmostEqual(k["gross_gmv"], sl["gmv"].sum(), places=4)
        self.assertAlmostEqual(k["variable_cm_per_order"], sl["variable_cm"].mean(), places=4)

    def test_slice_3_filter_safe_allocation_sben01_hour01_control(self) -> None:
        # Critical invariant: filtering to 1 store + 1 hour + control arm MUST NOT absorb full ₹2,300/night!
        sl = self.post[
            (self.post["store_id"] == "SBEN01")
            & (self.post["local_hour"] == 1)
            & (self.post["experiment_group"] == "control")
        ]
        self.assertGreater(len(sl), 0)
        # Full SBEN01 fixed cost across 56 nights is 56 * 2300 = 128,800
        # Subset allocated fixed cost MUST be strictly much smaller!
        alloc_sub = sl["allocated_fixed_cost"].sum()
        self.assertLess(alloc_sub, 56 * 2300.0 * 0.35)
        k = compute_core_kpis(sl)
        self.assertAlmostEqual(
            k["fully_loaded_cm_per_order"],
            (sl["variable_cm"].sum() - alloc_sub) / len(sl),
            places=6,
        )

    def test_ask_data_guardrails(self) -> None:
        tables = {
            "exp_summary": pd.read_csv(OUTPUTS_DIR / "experiment_summary.csv"),
            "weekly": pd.read_csv(OUTPUTS_DIR / "weekly_experiment_effects.csv"),
            "breakeven": pd.read_csv(OUTPUTS_DIR / "break_even.csv"),
            "city_week_summary": pd.read_csv(OUTPUTS_DIR / "city_week_rule_summary.csv"),
            "cleaning_summary": json.loads((OUTPUTS_DIR / "cleaning_summary.json").read_text(encoding="utf-8")),
            "forecast_pnl": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_pnl_bridge.csv"),
            "bonus_summary": json.loads((OUTPUTS_DIR / "bonus_summary.json").read_text(encoding="utf-8")),
            "halo_causal": pd.read_csv(OUTPUTS_DIR / "bonus_daytime_halo_causal.csv"),
        }
        r1 = answer_question("What is the contribution margin per night order in Hyderabad?", self.orders, tables)
        self.assertTrue(r1["supported"])
        self.assertIn("-52.14", r1["answer"])
        r2 = answer_question("What is the weather on Mars tomorrow?", self.orders, tables)
        self.assertFalse(r2["supported"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
