"""Independent dual-method Pandas cross-verification for Q1–Q12 & filter-safe KPIs."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.config import (
    LAUNCH_TS_IST,
    ORDERS_CLEAN_PATH,
    RAW_COST_RIDER,
    RAW_EXPERIMENT,
    RAW_ORDERS,
    REFUNDS_CLEAN_PATH,
    STORE_NIGHTS_PATH,
    USERS_EXPERIMENT_PATH,
    load_cost_sheet,
)
from src.metrics import answer_all_12_questions, compute_core_kpis


class TestM3TwelveQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = answer_all_12_questions(write_outputs=False)
        cls.num = cls.res["numeric"]
        cls.orders = pd.read_parquet(ORDERS_CLEAN_PATH)
        cls.refunds = pd.read_parquet(REFUNDS_CLEAN_PATH)
        cls.users = pd.read_parquet(USERS_EXPERIMENT_PATH)
        cls.sn = pd.read_parquet(STORE_NIGHTS_PATH)
        cls.cost = load_cost_sheet()

    def test_dual_method_q1_to_q9_q12(self) -> None:
        o = self.orders
        post = o[o["order_ts_ist"] >= LAUNCH_TS_IST]
        pn = post[post["local_hour"].isin([0, 1, 2, 3])]
        pd_ = post[~post["local_hour"].isin([0, 1, 2, 3])]

        # Q1 independent check via row count
        self.assertEqual(self.num["q1"], len(o))

        # Q2 independent check directly from orders GMV minus refunds_clean!
        gmv_city = post.groupby("city")["gmv"].sum()
        ref_city = (
            self.refunds[self.refunds["orig_is_post_launch"]]
            .groupby("city")["refund_amount"]
            .sum()
        )
        net_city = (gmv_city - ref_city).to_dict()
        for city, val in net_city.items():
            self.assertAlmostEqual(self.num["q2_net_gmv_by_city"][city], val, places=4)

        # Q3 independent check via value_counts
        vc = post["is_night"].value_counts(normalize=True) * 100.0
        self.assertAlmostEqual(self.num["q3_night_share_pct"], vc[True], places=6)

        # Q4 independent check via .mean()
        self.assertAlmostEqual(self.num["q4_night_aov"], pn["gmv"].mean(), places=6)
        self.assertAlmostEqual(self.num["q4_day_aov"], pd_["gmv"].mean(), places=6)

        # Q5 independent check
        self.assertAlmostEqual(
            self.num["q5_night_ontime_pct"],
            (pn["delivered_minutes"] <= pn["promised_minutes"]).sum() / len(pn) * 100.0,
            places=6,
        )
        self.assertAlmostEqual(
            self.num["q5_day_ontime_pct"],
            (pd_["delivered_minutes"] <= pd_["promised_minutes"]).sum() / len(pd_) * 100.0,
            places=6,
        )

        # Q6 independent check rebuilding formula straight from cost_sheet + rider csv!
        rider = pd.read_csv(RAW_COST_RIDER).set_index("hour")["rider_cost_per_order"].to_dict()
        gm = self.cost["gross_margin_on_goods"]
        pkg = self.cost["packaging_cost_per_order"]
        sn_fixed = self.cost["night_store_cost_per_store_per_night_inr"]

        pn_rc = pn["local_hour"].map(rider)
        pn_cm_total = (gm * (pn["gmv"] - pn["discount"]) + pn["delivery_fee"] - pn_rc - pkg).sum()
        self.assertAlmostEqual(self.num["q6_night_var_cm"], pn_cm_total / len(pn), places=4)
        self.assertAlmostEqual(
            self.num["q6_night_full_cm"], (pn_cm_total - 896 * sn_fixed) / len(pn), places=4
        )
        pd_rc = pd_["local_hour"].map(rider)
        pd_cm_total = (gm * (pd_["gmv"] - pd_["discount"]) + pd_["delivery_fee"] - pd_rc - pkg).sum()
        self.assertAlmostEqual(self.num["q6_day_cm"], pd_cm_total / len(pd_), places=4)

        # Q7 independent check via pivot
        for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
            sub = pn[pn["city"] == city]
            rc = sub["local_hour"].map(rider)
            tot = (gm * (sub["gmv"] - sub["discount"]) + sub["delivery_fee"] - rc - pkg).sum()
            # 4 stores * 56 nights = 224 store-nights per city
            self.assertAlmostEqual(self.num["q7_by_city"][city], (tot - 224 * sn_fixed) / len(sub), places=4)

        # Q8 independent check via value_counts
        cnts = pn["customer_id"].value_counts()
        self.assertAlmostEqual(self.num["q8_night_repeat_pct"], (cnts >= 2).sum() / len(cnts) * 100.0, places=6)

        # Q9 independent check directly from refunds_clean!
        ref_n = self.refunds[self.refunds["orig_is_post_launch"] & self.refunds["orig_is_night"]]["refund_amount"].sum()
        ref_d = self.refunds[self.refunds["orig_is_post_launch"] & (~self.refunds["orig_is_night"])]["refund_amount"].sum()
        self.assertAlmostEqual(self.num["q9_night_refund_pct"], ref_n / pn["gmv"].sum() * 100.0, places=6)
        self.assertAlmostEqual(self.num["q9_day_refund_pct"], ref_d / pd_["gmv"].sum() * 100.0, places=6)

        # Q10 & Q11 independent raw check
        raw = pd.read_csv(RAW_ORDERS, usecols=["order_id", "source_system"])
        self.assertEqual(self.num["q10_dups_removed"], int(raw.duplicated(subset=["order_id"]).sum()))
        self.assertEqual(self.num["q11_raw_utc_rows"], int((raw["source_system"] == "legacy_pos").sum()))

        # Q12 independent check directly from raw experiment_assignment.csv
        exp_raw = pd.read_csv(RAW_EXPERIMENT)
        n_ctrl = (exp_raw["experiment_group"] == "control").sum()
        n_free = (exp_raw["experiment_group"] == "free_delivery").sum()
        ord_ctrl = (pn["experiment_group"] == "control").sum()
        ord_free = (pn["experiment_group"] == "free_delivery").sum()
        self.assertAlmostEqual(self.num["q12_ctrl_mean"], ord_ctrl / n_ctrl, places=8)
        self.assertAlmostEqual(self.num["q12_free_mean"], ord_free / n_free, places=8)
        self.assertAlmostEqual(
            self.num["q12_lift_pct"],
            ((ord_free / n_free) - (ord_ctrl / n_ctrl)) / (ord_ctrl / n_ctrl) * 100.0,
            places=6,
        )

    def test_answers_table_complete(self) -> None:
        df = self.res["answers_df"]
        self.assertEqual(len(df), 12)
        self.assertEqual(df["question_id"].tolist(), [f"Q{i}" for i in range(1, 13)])
        self.assertTrue((df["pandas_query"].str.len() > 5).all())

    def test_filter_safe_kpis_helper(self) -> None:
        post_night = self.orders[self.orders["is_post_launch"] & self.orders["is_night"]]
        k = compute_core_kpis(post_night, self.users, include_zero_order_denom=True)
        self.assertAlmostEqual(k["fully_loaded_cm_per_order"], self.num["q6_night_full_cm"], places=4)
        self.assertAlmostEqual(k["orders_per_assigned_user"], len(post_night) / 42000, places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
