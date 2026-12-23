"""Automated M1 data-quality & invariant test suite (built-in unittest, zero extra deps)."""

from __future__ import annotations

import json
import unittest
import pandas as pd

from src.config import (
    CANONICAL_CITIES,
    LAUNCH_TS_IST,
    ORDERS_CLEAN_PATH,
    ORDERS_EXCLUDED_PATH,
    OUTPUTS_DIR,
    REFUNDS_CLEAN_PATH,
    STORE_NIGHTS_PATH,
    USERS_EXPERIMENT_PATH,
    hour_band_from_hour,
)
from src.cleaning import _normalize_timestamps_ist


class TestM1Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orders = pd.read_parquet(ORDERS_CLEAN_PATH)
        cls.refunds = pd.read_parquet(REFUNDS_CLEAN_PATH)
        cls.excluded = pd.read_parquet(ORDERS_EXCLUDED_PATH)
        cls.users = pd.read_parquet(USERS_EXPERIMENT_PATH)
        cls.store_nights = pd.read_parquet(STORE_NIGHTS_PATH)
        with (OUTPUTS_DIR / "cleaning_summary.json").open("r", encoding="utf-8") as fh:
            cls.summary = json.load(fh)

    def test_orders_clean_invariants(self) -> None:
        self.assertTrue(self.orders["order_id"].is_unique, "order_id must be unique")
        self.assertEqual(set(self.orders["status"].unique()), {"DELIVERED"})
        self.assertFalse(self.orders["is_test"].any(), "No test orders allowed")
        self.assertEqual(set(self.orders["city"].unique()), set(CANONICAL_CITIES))
        self.assertEqual(int(self.orders["delivered_minutes"].isna().sum()), 0)
        self.assertEqual(int(self.orders["experiment_group"].isna().sum()), 0)
        self.assertTrue((self.orders["gmv"] > 0).all())
        self.assertTrue((self.orders["discount"] >= 0).all())
        self.assertTrue((self.orders["discount"] <= self.orders["gmv"]).all())

    def test_reconciliation_exact(self) -> None:
        s = self.summary
        lhs = (
            s["raw_rows"]
            - s["total_duplicates_removed_q10"]
            - s["refund_rows_clean"]
            - len(self.excluded)
        )
        self.assertEqual(lhs, len(self.orders))
        self.assertEqual(s["raw_utc_rows_q11"], 102224)
        self.assertEqual(s["total_duplicates_removed_q10"], 3702)
        self.assertEqual(s["raw_exact_duplicates"], 1133)
        self.assertEqual(len(self.orders), 316981)
        self.assertEqual(s["tz_proof"]["max_diff_seconds"], 0.0)

    def test_ist_timezone_boundaries(self) -> None:
        # 23:59 -> day, 00:00 -> night, 03:59 -> night, 04:00 -> day
        sample = pd.DataFrame(
            {
                "source_system": ["app", "app", "legacy_pos", "legacy_pos"],
                "created_at": [
                    "2026-09-28 23:59:59",  # IST 23:59 -> Day
                    "2026-09-29 00:00:00",  # IST 00:00 -> Night
                    "2026-09-28T22:29:59Z",  # IST 03:59:59 -> Night
                    "2026-09-28T22:30:00Z",  # IST 04:00:00 -> Day
                ],
            }
        )
        ts = _normalize_timestamps_ist(sample)
        hours = ts.dt.hour.tolist()
        self.assertEqual(hours, [23, 0, 3, 4])
        is_night = [h in (0, 1, 2, 3) for h in hours]
        self.assertEqual(is_night, [False, True, True, False])
        self.assertEqual(hour_band_from_hour(0), "Night (00-04)")
        self.assertEqual(hour_band_from_hour(3), "Night (00-04)")
        self.assertNotEqual(hour_band_from_hour(4), "Night (00-04)")

    def test_no_pre_launch_night_orders(self) -> None:
        pre_night = self.orders[(self.orders["order_ts_ist"] < LAUNCH_TS_IST) & self.orders["is_night"]]
        self.assertEqual(len(pre_night), 0)

    def test_night_orders_only_from_night_enabled_stores(self) -> None:
        night = self.orders[self.orders["is_night"]]
        self.assertTrue(night["night_enabled"].all())

    def test_refunds_clean_invariants(self) -> None:
        self.assertTrue(self.refunds["refund_id"].is_unique)
        self.assertTrue((self.refunds["refund_amount"] > 0).all())
        self.assertEqual(int(self.refunds["orig_order_ts_ist"].isna().sum()), 0)
        self.assertTrue(
            set(self.refunds["orig_order_id"]).issubset(set(self.orders["order_id"]))
        )
        # No fan-out when aggregated back to orders_clean
        self.assertAlmostEqual(
            self.refunds["refund_amount"].sum(), self.orders["refund_amount"].sum(), places=4
        )
        self.assertAlmostEqual(
            self.refunds["refund_margin_reversal"].sum(),
            self.orders["refund_margin_reversal"].sum(),
            places=4,
        )

    def test_users_experiment_invariants(self) -> None:
        self.assertEqual(len(self.users), 42000)
        self.assertTrue(self.users["customer_id"].is_unique)
        self.assertEqual(set(self.users["experiment_group"].unique()), {"control", "free_delivery"})
        self.assertTrue((self.users["pre_orders"] == 0).any(), "Zero-order users must be preserved")

    def test_store_nights_and_fixed_cost_reconciliation(self) -> None:
        self.assertEqual(len(self.store_nights), 896)
        self.assertTrue(self.store_nights["store_night_id"].is_unique)
        self.assertTrue((self.store_nights["fixed_cost"] == 2300.0).all())
        total_fixed = self.store_nights["fixed_cost"].sum()
        self.assertAlmostEqual(total_fixed, 896 * 2300.0, places=4)
        total_alloc = self.orders["allocated_fixed_cost"].sum()
        total_unalloc = self.store_nights["unallocated_zero_order_fixed_cost"].sum()
        self.assertAlmostEqual(total_alloc + total_unalloc, total_fixed, places=4)
        # Every non-zero store-night allocates to exactly 2300
        post_night = self.orders[self.orders["is_night"] & self.orders["is_post_launch"]]
        per_sn = post_night.groupby(["store_id", "local_date"])["allocated_fixed_cost"].sum()
        self.assertTrue(((per_sn - 2300.0).abs() < 1e-6).all())
        # Day orders carry zero night fixed-cost allocation
        self.assertEqual(self.orders.loc[~self.orders["is_night"], "allocated_fixed_cost"].sum(), 0.0)

    def test_experiment_waiver_fee_compliance(self) -> None:
        post = self.orders[self.orders["is_post_launch"]]
        day_fees = set(post.loc[~post["is_night"], "delivery_fee"].unique())
        ctrl_night = set(post.loc[post["is_night"] & (post["experiment_group"] == "control"), "delivery_fee"].unique())
        free_night = set(post.loc[post["is_night"] & (post["experiment_group"] == "free_delivery"), "delivery_fee"].unique())
        self.assertEqual(day_fees, {15.0})
        self.assertEqual(ctrl_night, {25.0})
        self.assertEqual(free_night, {0.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
