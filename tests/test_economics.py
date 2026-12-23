"""Automated M2 accounting reconciliation, scenario, and break-even tests."""

from __future__ import annotations

import unittest
import numpy as np

from src.economics import run_economics_analysis


class TestM2Economics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.econ = run_economics_analysis(write_outputs=False)

    def test_city_totals_reconcile_to_all_night(self) -> None:
        ce = self.econ["city_economics"]
        sn = self.econ["store_nights"]
        self.assertEqual(int(ce["orders"].sum()), 29343)
        self.assertEqual(int(ce["store_nights"].sum()), 896)
        self.assertAlmostEqual(ce["fixed_cost"].sum(), 896 * 2300.0, places=4)
        self.assertAlmostEqual(ce["fixed_cost"].sum(), sn["fixed_cost"].sum(), places=4)
        self.assertAlmostEqual(
            ce["variable_cm"].sum() - ce["fixed_cost"].sum(),
            ce["total_cm_baseline"].sum(),
            places=4,
        )
        self.assertAlmostEqual(
            ce["variable_cm"].sum() - ce["refund_margin_reversal"].sum() - ce["fixed_cost"].sum(),
            ce["total_cm_after_refrev"].sum(),
            places=4,
        )

    def test_store_totals_reconcile_to_city_totals(self) -> None:
        ce = self.econ["city_economics"]
        se = self.econ["store_economics"]
        self.assertEqual(len(se), 16)
        self.assertEqual(int(se["orders"].sum()), int(ce["orders"].sum()))
        self.assertAlmostEqual(se["total_cm_after_refrev"].sum(), ce["total_cm_after_refrev"].sum(), places=4)
        self.assertAlmostEqual(se["cum_net_cm_after_refrev"].iloc[-1], ce["total_cm_after_refrev"].sum(), places=4)

    def test_refund_sensitivity_not_double_counted(self) -> None:
        rs = self.econ["refund_sensitivity"]
        night = rs[rs["segment"] == "Night (00-04 IST)"].set_index("case")
        base_net = night.loc["1. Baseline (cost_sheet.json verbatim)", "total_net_cm"]
        ref_net = night.loc["2. Economic Recommended (22% refund-margin reversal)", "total_net_cm"]
        stress_net = night.loc["3. Severe Stress (100% refunded GMV cash loss)", "total_net_cm"]
        # Ordering must hold: baseline > 22% reversal > 100% GMV cash stress
        self.assertGreater(base_net, ref_net)
        self.assertGreater(ref_net, stress_net)

    def test_scenarios_and_four_week_rule_structure(self) -> None:
        sc = self.econ["scenarios"]
        self.assertEqual(len(sc), 7)  # A, B, C, D1, D2, E1, E2
        obs = sc[sc["scenario"] == "A. Observed Mix"].iloc[0]
        self.assertEqual(int(obs["night_orders"]), 29343)
        self.assertAlmostEqual(obs["delta_vs_observed_refrev"], 0.0, places=4)

        cw = self.econ["city_week_rule"]
        cws = self.econ["city_week_summary"]
        self.assertEqual(len(cw), 32)  # 4 cities x 8 weeks
        self.assertEqual(len(cws), 4)
        self.assertEqual(int(cw["store_nights"].sum()), 896)

    def test_waterfall_closes_exactly(self) -> None:
        wf = self.econ["waterfall"].set_index("step")["inr_per_order"]
        check = (
            wf["Merch CM (22%)"]
            + wf["Delivery Fee"]
            + wf["Rider Cost"]
            + wf["Packaging"]
            + wf["Refund Margin Rev."]
            + wf["Fixed Store Cost"]
        )
        self.assertAlmostEqual(check, wf["Net CM / Order"], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
