"""Automated M4 experiment invariants, ITT denominator, bootstrap seed & panel tests."""

from __future__ import annotations

import unittest
import numpy as np

from src.experiment import run_experiment_analysis


class TestM4Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Fast 1,000-rep run for unit test speed; full 5,000-rep run writes outputs
        cls.exp = run_experiment_analysis(n_reps=1000, write_outputs=False)

    def test_itt_denominator_preserves_zero_order_users(self) -> None:
        uo = self.exp["user_outcomes"]
        self.assertEqual(len(uo), 42000)
        self.assertTrue((uo["night_orders"] == 0).any())
        smry = self.exp["summary"].set_index("metric")
        self.assertEqual(int(smry.loc["night_orders", "n_free"]), 21098)
        self.assertEqual(int(smry.loc["night_orders", "n_control"]), 20902)
        self.assertEqual(int(uo["night_orders"].sum()), 29343)

    def test_balance_and_srm_valid(self) -> None:
        self.assertFalse(self.exp["srm"]["srm_detected_p001"])
        self.assertTrue((self.exp["balance"]["abs_smd"] < 0.1).all())

    def test_weekly_panel_sums_to_total_night_orders(self) -> None:
        wk = self.exp["weekly"]
        self.assertEqual(len(wk), 8)
        n_free = 21098
        n_ctrl = 20902
        total_ord = (wk["free_orders_per_user"] * n_free + wk["control_orders_per_user"] * n_ctrl).sum()
        self.assertAlmostEqual(total_ord, 29343.0, places=4)

    def test_bootstrap_ci_brackets_point_estimate(self) -> None:
        for _, r in self.exp["summary"].iterrows():
            self.assertLessEqual(r["abs_ci_low"], r["abs_diff"])
            self.assertLessEqual(r["abs_diff"], r["abs_ci_high"])
            self.assertLessEqual(r["rel_ci_low_pct"], r["rel_lift_pct"])
            self.assertLessEqual(r["rel_lift_pct"], r["rel_ci_high_pct"])

    def test_cate_fdr_monotonic_and_bounded(self) -> None:
        cate = self.exp["cate"]
        self.assertTrue(((cate["orders_fdr_q"] >= 0) & (cate["orders_fdr_q"] <= 1)).all())
        self.assertTrue((cate["orders_fdr_q"] >= cate["orders_p_raw"] - 1e-12).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
