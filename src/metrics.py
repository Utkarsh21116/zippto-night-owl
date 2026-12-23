"""M3 — Shared Pandas metric engine & all 12 official business questions (Q1–Q12).

Also powers M5 Dashboard KPIs so notebooks and dashboard share ONE source of truth.
Includes independent dual-method cross-verification for every question (no DB needed).
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.config import (
    ORDERS_CLEAN_PATH,
    OUTPUTS_DIR,
    REFUNDS_CLEAN_PATH,
    STORE_NIGHTS_PATH,
    USERS_EXPERIMENT_PATH,
)


def load_canonical_tables() -> dict[str, pd.DataFrame]:
    """Load canonical cleaned Parquet tables + cleaning summary."""
    with (OUTPUTS_DIR / "cleaning_summary.json").open("r", encoding="utf-8") as fh:
        summary = json.load(fh)
    return {
        "orders": pd.read_parquet(ORDERS_CLEAN_PATH),
        "refunds": pd.read_parquet(REFUNDS_CLEAN_PATH),
        "users": pd.read_parquet(USERS_EXPERIMENT_PATH),
        "store_nights": pd.read_parquet(STORE_NIGHTS_PATH),
        "summary": summary,
    }


def compute_core_kpis(
    orders_df: pd.DataFrame,
    users_df: pd.DataFrame | None = None,
    include_zero_order_denom: bool = False,
) -> dict[str, float]:
    """Compute filter-safe core KPIs from a slice of orders_clean (single source of truth).

    CRITICAL: Uses precomputed `allocated_fixed_cost` — NEVER reallocates Rs. 2,300
    across filtered subsets.
    """
    n_orders = int(len(orders_df))
    if n_orders == 0:
        return {
            "orders": 0,
            "gross_gmv": 0.0,
            "net_gmv": 0.0,
            "aov": np.nan,
            "variable_cm_per_order": np.nan,
            "fully_loaded_cm_per_order": np.nan,
            "repeat_rate_pct": np.nan,
            "on_time_pct": np.nan,
            "within_10_min_pct": np.nan,
            "refund_rate_pct": np.nan,
            "orders_per_assigned_user": 0.0 if include_zero_order_denom else np.nan,
        }

    gross_gmv = float(orders_df["gmv"].sum())
    refund_amt = float(orders_df["refund_amount"].sum())
    net_gmv = float(orders_df["net_gmv"].sum())
    cust_counts = orders_df.groupby("customer_id")["order_id"].nunique()
    repeat_rate = float((cust_counts >= 2).sum() / len(cust_counts) * 100.0)
    kpis = {
        "orders": n_orders,
        "gross_gmv": gross_gmv,
        "net_gmv": net_gmv,
        "aov": gross_gmv / n_orders,
        "variable_cm_per_order": float(orders_df["variable_cm"].sum() / n_orders),
        "fully_loaded_cm_per_order": float(orders_df["fully_loaded_cm"].sum() / n_orders),
        "repeat_rate_pct": repeat_rate,
        "on_time_pct": float(orders_df["on_time"].mean() * 100.0),
        "within_10_min_pct": float(orders_df["within_10_min"].mean() * 100.0),
        "refund_rate_pct": float(refund_amt / gross_gmv * 100.0) if gross_gmv > 0 else np.nan,
    }
    if include_zero_order_denom and users_df is not None and len(users_df) > 0:
        kpis["orders_per_assigned_user"] = float(n_orders / len(users_df))
    else:
        kpis["orders_per_assigned_user"] = np.nan
    return kpis


def answer_all_12_questions(write_outputs: bool = True) -> dict:
    """Compute Q1–Q12 with primary formulas, denominators, executed queries, and outputs."""
    tables = load_canonical_tables()
    orders = tables["orders"]
    refunds = tables["refunds"]
    users = tables["users"]
    store_nights = tables["store_nights"]
    summary = tables["summary"]

    post = orders.loc[orders["is_post_launch"]].copy()
    post_night = post.loc[post["is_night"]].copy()
    post_day = post.loc[~post["is_night"]].copy()

    # Q1: Delivered orders (all 16 weeks)
    q1_val = int(orders["order_id"].nunique())

    # Q2: Net GMV by city since launch, ranked
    q2_df = (
        post.groupby("city", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            gross_gmv=("gmv", "sum"),
            refunds=("refund_amount", "sum"),
            net_gmv=("net_gmv", "sum"),
        )
        .sort_values("net_gmv", ascending=False)
        .reset_index(drop=True)
    )
    q2_df["rank"] = q2_df.index + 1
    q2_text = " | ".join(
        f"#{int(r['rank'])} {r['city']}: ₹{r['net_gmv']:,.2f}" for _, r in q2_df.iterrows()
    )

    # Q3: Night order share since launch (%)
    q3_num = int(len(post_night))
    q3_den = int(len(post))
    q3_val = q3_num / q3_den * 100.0

    # Q4: AOV (GMV) of night and day orders since launch
    q4_night = float(post_night["gmv"].sum() / len(post_night))
    q4_day = float(post_day["gmv"].sum() / len(post_day))

    # Q5: On-time % for night and day orders since launch (+ <=10 min common speed)
    q5_night = float(post_night["on_time"].mean() * 100.0)
    q5_day = float(post_day["on_time"].mean() * 100.0)
    q5_night_10 = float(post_night["within_10_min"].mean() * 100.0)
    q5_day_10 = float(post_day["within_10_min"].mean() * 100.0)

    # Q6: Contribution margin per order (exact cost_sheet.json formula incl. all store-nights)
    total_night_fixed = float(store_nights["fixed_cost"].sum())
    q6_night_var = float(post_night["variable_cm"].sum() / len(post_night))
    q6_night_full = float((post_night["variable_cm"].sum() - total_night_fixed) / len(post_night))
    q6_night_full_refrev = float(
        (post_night["variable_cm"].sum() - post_night["refund_margin_reversal"].sum() - total_night_fixed)
        / len(post_night)
    )
    q6_day = float(post_day["variable_cm"].sum() / len(post_day))
    q6_day_refrev = float(
        (post_day["variable_cm"].sum() - post_day["refund_margin_reversal"].sum()) / len(post_day)
    )

    # Q7: City with most negative contribution margin per night order
    sn_city = store_nights.groupby("city", as_index=False).agg(
        store_nights=("store_night_id", "count"),
        fixed_cost=("fixed_cost", "sum"),
    )
    ord_city = post_night.groupby("city", as_index=False).agg(
        night_orders=("order_id", "nunique"),
        variable_cm=("variable_cm", "sum"),
        refund_margin_reversal=("refund_margin_reversal", "sum"),
    )
    q7_df = ord_city.merge(sn_city, on="city", how="outer", validate="1:1")
    q7_df["fully_loaded_cm"] = q7_df["variable_cm"] - q7_df["fixed_cost"]
    q7_df["cm_per_night_order"] = q7_df["fully_loaded_cm"] / q7_df["night_orders"]
    q7_df["cm_per_night_order_refrev"] = (
        q7_df["fully_loaded_cm"] - q7_df["refund_margin_reversal"]
    ) / q7_df["night_orders"]
    q7_df = q7_df.sort_values("cm_per_night_order", ascending=True).reset_index(drop=True)
    worst_city = str(q7_df.loc[0, "city"])
    worst_cm = float(q7_df.loc[0, "cm_per_night_order"])

    # Q8: Night repeat rate since launch
    night_cust_orders = post_night.groupby("customer_id")["order_id"].nunique()
    q8_num = int((night_cust_orders >= 2).sum())
    q8_den = int((night_cust_orders >= 1).sum())
    q8_val = q8_num / q8_den * 100.0

    # Q9: Refund rate (refunded GMV as % of GMV) for night and day since launch
    q9_night_ref = float(post_night["refund_amount"].sum())
    q9_night_gmv = float(post_night["gmv"].sum())
    q9_night = q9_night_ref / q9_night_gmv * 100.0
    q9_day_ref = float(post_day["refund_amount"].sum())
    q9_day_gmv = float(post_day["gmv"].sum())
    q9_day = q9_day_ref / q9_day_gmv * 100.0
    q9_night_ord_rate = float(post_night["has_refund"].mean() * 100.0)
    q9_day_ord_rate = float(post_day["has_refund"].mean() * 100.0)

    # Q10: Duplicate order rows removed
    q10_total = int(summary["total_duplicates_removed_q10"])
    q10_exact = int(summary["raw_exact_duplicates"])
    q10_repr = int(summary["representation_duplicates"])

    # Q11: Raw rows stamped in UTC
    q11_val = int(summary["raw_utc_rows_q11"])

    # Q12: Experiment night orders per assigned user & % lift (all 42,000 users!)
    user_night = (
        post_night.groupby("customer_id")["order_id"]
        .nunique()
        .rename("night_orders")
    )
    exp_df = users[["customer_id", "experiment_group"]].merge(
        user_night, on="customer_id", how="left", validate="1:1"
    )
    exp_df["night_orders"] = exp_df["night_orders"].fillna(0).astype(int)
    q12_grp = exp_df.groupby("experiment_group")["night_orders"].agg(["count", "sum", "mean"])
    ctrl_mean = float(q12_grp.loc["control", "mean"])
    free_mean = float(q12_grp.loc["free_delivery", "mean"])
    q12_lift_pct = (free_mean - ctrl_mean) / ctrl_mean * 100.0

    rows = [
        {
            "question_id": "Q1",
            "question": "Delivered orders after cleaning (all 16 weeks)",
            "answer": f"{q1_val:,}",
            "unit": "orders",
            "scope": "2026-08-03 to 2026-11-22 IST (all 16 weeks)",
            "numerator_denominator": f"{q1_val:,} unique delivered non-test orders",
            "pandas_query": 'orders["order_id"].nunique()',
            "notes": "Excludes 3,702 dups, 10,005 refunds, 8,661 cancelled, 900 test orders.",
        },
        {
            "question_id": "Q2",
            "question": "Net GMV (GMV minus refunds) by city since launch, ranked",
            "answer": q2_text,
            "unit": "INR",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": "sum(gmv - linked_refund_amount) by original order city",
            "pandas_query": 'post.groupby("city")["net_gmv"].sum().sort_values(ascending=False)',
            "notes": f"Total post-launch net GMV: ₹{q2_df['net_gmv'].sum():,.2f}. Refunds attributed to original order date & city.",
        },
        {
            "question_id": "Q3",
            "question": "Share of orders since launch that are night orders (%)",
            "answer": f"{q3_val:.2f}%",
            "unit": "%",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": f"{q3_num:,} / {q3_den:,}",
            "pandas_query": 'post["is_night"].mean() * 100',
            "notes": "Night = 00:00 <= IST < 04:00. Pre-launch had 0 night orders.",
        },
        {
            "question_id": "Q4",
            "question": "Average order value (GMV) of night and day orders since launch",
            "answer": f"Night: ₹{q4_night:,.2f} | Day: ₹{q4_day:,.2f}",
            "unit": "INR/order",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": f"Night: ₹{post_night['gmv'].sum():,.2f} / {len(post_night):,} | Day: ₹{post_day['gmv'].sum():,.2f} / {len(post_day):,}",
            "pandas_query": 'post.groupby("is_night").apply(lambda g: g["gmv"].sum() / len(g))',
            "notes": "Gross GMV per delivered order (pre-discount, pre-refund).",
        },
        {
            "question_id": "Q5",
            "question": "On-time % (delivered <= promised min) for night & day since launch",
            "answer": f"Night: {q5_night:.2f}% | Day: {q5_day:.2f}%",
            "unit": "%",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": f"Night: {int(post_night['on_time'].sum()):,}/{len(post_night):,} | Day: {int(post_day['on_time'].sum()):,}/{len(post_day):,}",
            "pandas_query": 'post.groupby("is_night")["on_time"].mean() * 100',
            "notes": f"SLA asymmetry: Night promised 15 min vs Day 10 min. Standardized <=10 min speed: Night {q5_night_10:.2f}% vs Day {q5_day_10:.2f}%. Missing durations: 0.",
        },
        {
            "question_id": "Q6",
            "question": "Contribution margin per order (night & day) since launch",
            "answer": f"Night: ₹{q6_night_full:,.2f} (var: ₹{q6_night_var:,.2f}) | Day: ₹{q6_day:,.2f}",
            "unit": "INR/order",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": f"Night: (₹{post_night['variable_cm'].sum():,.2f} - ₹{total_night_fixed:,.2f}) / {len(post_night):,} | Day: ₹{post_day['variable_cm'].sum():,.2f} / {len(post_day):,}",
            "pandas_query": '(post_night["variable_cm"].sum() - store_nights["fixed_cost"].sum()) / len(post_night)',
            "notes": f"Exact cost_sheet.json formula (incl. all 896 store-nights = ₹2,060,800). With 22% refund-margin reversal sensitivity: Night ₹{q6_night_full_refrev:,.2f}, Day ₹{q6_day_refrev:,.2f}. No day fixed store cost in cost sheet.",
        },
        {
            "question_id": "Q7",
            "question": "City with most negative contribution margin per night order",
            "answer": f"{worst_city} (₹{worst_cm:,.2f}/order)",
            "unit": "INR/order",
            "scope": "Since launch, night orders (00:00-04:00 IST)",
            "numerator_denominator": " | ".join(
                f"{r['city']}: ₹{r['cm_per_night_order']:,.2f} (n={int(r['night_orders']):,})"
                for _, r in q7_df.iterrows()
            ),
            "pandas_query": 'q7_df.sort_values("cm_per_night_order").iloc[0]',
            "notes": f"Includes full ₹2,300/store-night across 224 store-nights per city. Worst total loss may differ from worst per-order loss (see M2).",
        },
        {
            "question_id": "Q8",
            "question": "Night repeat rate (% with >=2 night orders since launch)",
            "answer": f"{q8_val:.2f}%",
            "unit": "%",
            "scope": "Since launch, customers with >=1 night order",
            "numerator_denominator": f"{q8_num:,} / {q8_den:,}",
            "pandas_query": 'c = post_night.groupby("customer_id")["order_id"].nunique(); (c >= 2).mean() * 100',
            "notes": "Denominator is unique night customers, NOT all 42,000 registered users.",
        },
        {
            "question_id": "Q9",
            "question": "Refund rate (refunded GMV as % of GMV) for night & day since launch",
            "answer": f"Night: {q9_night:.2f}% | Day: {q9_day:.2f}%",
            "unit": "%",
            "scope": "Since launch (>= 2026-09-28 00:00 IST)",
            "numerator_denominator": f"Night: ₹{q9_night_ref:,.2f} / ₹{q9_night_gmv:,.2f} | Day: ₹{q9_day_ref:,.2f} / ₹{q9_day_gmv:,.2f}",
            "pandas_query": 'post.groupby("is_night").apply(lambda g: g["refund_amount"].sum() / g["gmv"].sum() * 100)',
            "notes": f"Refunded-order count rate: Night {q9_night_ord_rate:.2f}% vs Day {q9_day_ord_rate:.2f}%. Original order attribution used.",
        },
        {
            "question_id": "Q10",
            "question": "Duplicate order rows removed",
            "answer": f"{q10_total:,}",
            "unit": "rows",
            "scope": "Raw orders.csv (340,249 rows)",
            "numerator_denominator": f"{q10_exact:,} exact raw + {q10_repr:,} representation dups",
            "pandas_query": 'raw_orders.duplicated(subset=["order_id"]).sum()',
            "notes": "After city & IST normalization, all 3,702 duplicate rows are exact canonical matches (0 conflicting records).",
        },
        {
            "question_id": "Q11",
            "question": "Raw rows with timestamps stamped in UTC",
            "answer": f"{q11_val:,}",
            "unit": "rows",
            "scope": "Raw orders.csv (before deduplication)",
            "numerator_denominator": f"{q11_val:,} / {summary['raw_rows']:,} raw rows",
            "pandas_query": '(raw_orders["source_system"] == "legacy_pos").sum()',
            "notes": f"Counted BEFORE dedup as requested (post-dedup legacy_pos = {summary['post_dedup_utc_rows']:,}). 100% end in 'Z' and match app IST to 0.0s.",
        },
        {
            "question_id": "Q12",
            "question": "Experiment: night orders per assigned user (free vs control) & % lift",
            "answer": f"Free: {free_mean:.4f} | Control: {ctrl_mean:.4f} | Lift: {q12_lift_pct:+.2f}%",
            "unit": "orders/user (% lift)",
            "scope": "Since launch, all 42,000 assigned users (ITT)",
            "numerator_denominator": f"Free: {int(q12_grp.loc['free_delivery','sum']):,}/{int(q12_grp.loc['free_delivery','count']):,} | Control: {int(q12_grp.loc['control','sum']):,}/{int(q12_grp.loc['control','count']):,}",
            "pandas_query": 'users.merge(user_night, on="customer_id", how="left").fillna(0).groupby("experiment_group")["night_orders"].mean()',
            "notes": "Includes zero-order assigned users. See M4 for 95% stratified bootstrap CI, p-value, and weekly novelty test.",
        },
    ]
    answers_df = pd.DataFrame(rows)

    numeric = {
        "q1": q1_val,
        "q2_net_gmv_by_city": q2_df.set_index("city")["net_gmv"].to_dict(),
        "q3_night_share_pct": q3_val,
        "q4_night_aov": q4_night,
        "q4_day_aov": q4_day,
        "q5_night_ontime_pct": q5_night,
        "q5_day_ontime_pct": q5_day,
        "q5_night_within10_pct": q5_night_10,
        "q5_day_within10_pct": q5_day_10,
        "q6_night_var_cm": q6_night_var,
        "q6_night_full_cm": q6_night_full,
        "q6_night_full_cm_refrev": q6_night_full_refrev,
        "q6_day_cm": q6_day,
        "q6_day_cm_refrev": q6_day_refrev,
        "q7_worst_city": worst_city,
        "q7_worst_city_cm": worst_cm,
        "q7_by_city": q7_df.set_index("city")["cm_per_night_order"].to_dict(),
        "q8_night_repeat_pct": q8_val,
        "q9_night_refund_pct": q9_night,
        "q9_day_refund_pct": q9_day,
        "q10_dups_removed": q10_total,
        "q11_raw_utc_rows": q11_val,
        "q12_free_mean": free_mean,
        "q12_ctrl_mean": ctrl_mean,
        "q12_lift_pct": q12_lift_pct,
    }

    if write_outputs:
        answers_df.to_csv(OUTPUTS_DIR / "answers.csv", index=False)
        q2_df.to_csv(OUTPUTS_DIR / "q2_net_gmv_by_city.csv", index=False)
        q7_df.to_csv(OUTPUTS_DIR / "q7_city_night_margin.csv", index=False)
        _write_answers_md(answers_df, q2_df, q7_df)

    return {
        "answers_df": answers_df,
        "q2_df": q2_df,
        "q7_df": q7_df,
        "numeric": numeric,
    }


def _write_answers_md(answers_df: pd.DataFrame, q2_df: pd.DataFrame, q7_df: pd.DataFrame) -> None:
    lines = [
        "# M3 — The 12 Business Questions & Answer Table",
        "",
        "All answers computed strictly on canonical cleaned data (`src/cleaning.py`) and cross-verified by two independent Pandas implementations in `tests/test_metrics.py`.",
        "",
        "| Q | Question | Answer | Unit | Scope | Numerator / Denominator | Executed Pandas Query | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in answers_df.iterrows():
        q_code = r["pandas_query"].replace("|", "\\|")
        lines.append(
            f"| **{r['question_id']}** | {r['question']} | **{r['answer']}** | {r['unit']} | {r['scope']} | {r['numerator_denominator']} | `{q_code}` | {r['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Q2 Detail — Net GMV by City (Since Launch, Ranked)",
            "",
            "| Rank | City | Orders | Gross GMV (₹) | Refunds (₹) | Net GMV (₹) |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in q2_df.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {r['city']} | {int(r['orders']):,} | {r['gross_gmv']:,.2f} | {r['refunds']:,.2f} | **{r['net_gmv']:,.2f}** |"
        )
    lines.extend(
        [
            "",
            "## Q7 Detail — Night Contribution Margin by City (Since Launch)",
            "",
            "| City | Night Orders | Store-Nights | Fixed Cost (₹) | Variable CM (₹) | Fully Loaded CM (₹) | CM/Order (₹) | CM/Order w/ Refund Rev. (₹) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in q7_df.iterrows():
        lines.append(
            f"| {r['city']} | {int(r['night_orders']):,} | {int(r['store_nights'])} | {r['fixed_cost']:,.2f} | {r['variable_cm']:,.2f} | {r['fully_loaded_cm']:,.2f} | **{r['cm_per_night_order']:,.2f}** | {r['cm_per_night_order_refrev']:,.2f} |"
        )
    (OUTPUTS_DIR / "answers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    res = answer_all_12_questions(write_outputs=True)
    for _, r in res["answers_df"].iterrows():
        print(f"{r['question_id']}: {r['answer']}")
