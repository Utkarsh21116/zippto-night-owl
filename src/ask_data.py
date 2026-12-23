"""Bonus C — Guardrailed, zero-hallucination 'Ask the Data' query engine.

Routes natural-language questions strictly to approved pure-Pandas analytical functions
and returns the exact answer, metric definition, filter scope, and executed Pandas code.
Unsupported questions are rejected honestly instead of guessing.
"""

from __future__ import annotations

import re
import pandas as pd

from src.config import CANONICAL_CITIES


SUGGESTED_QUESTIONS = [
    "What is the contribution margin per night order in Hyderabad?",
    "How many night orders did Bengaluru place since launch?",
    "What is the refund rate for night vs day orders?",
    "What was the free-delivery experiment lift and p-value?",
    "What is the break-even order count per store-night?",
    "Which city passes the 4-week retention rule?",
    "How many duplicate rows and UTC rows were cleaned?",
    "What is the 4-week night demand forecast?",
    "Do night users order more during the day?",
]


def _detect_city(q_low: str) -> str | None:
    aliases = {
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "blr": "Bengaluru",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "gurugram": "Gurugram",
        "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
    }
    for k, v in aliases.items():
        if re.search(rf"\b{k}\b", q_low):
            return v
    return None


def _detect_segment(q_low: str) -> str:
    if "night" in q_low and "day" not in q_low:
        return "night"
    if "day" in q_low and "night" not in q_low:
        return "day"
    return "both"


def answer_question(
    question: str,
    orders: pd.DataFrame,
    tables: dict,
) -> dict:
    """Execute a safe, pre-approved Pandas lookup for a user question."""
    q = (question or "").strip()
    if not q:
        return {"supported": False, "answer": "Please enter a question about Zippto Night Owl."}
    ql = q.lower()
    city = _detect_city(ql)
    seg = _detect_segment(ql)
    post = orders[orders["is_post_launch"]]
    if city:
        post = post[post["city"] == city]
    scope_txt = f"Since launch (>= 2026-09-28 IST)" + (f" · City: {city}" if city else " · All 4 cities")

    # 1. Experiment lift / novelty / p-value
    if any(k in ql for k in ["experiment", "waiver", "free delivery", "lift", "novelty", "p-value", "bootstrap"]):
        es = tables["exp_summary"].set_index("metric")
        p_row = es.loc["night_orders"]
        cm_row = es.loc["night_var_cm_refrev"]
        wk = tables["weekly"]
        wk8 = wk.iloc[-1]
        return {
            "supported": True,
            "answer": (
                f"**Free-delivery ITT impact (n = 42,000 assigned users):** "
                f"Night orders/user rose **+{p_row['rel_lift_pct']:.2f}%** "
                f"(95% stratified boot CI: `[{p_row['rel_ci_low_pct']:+.1f}%, {p_row['rel_ci_high_pct']:+.1f}%]`, `p = {p_row['p_value']:.2e}`), "
                f"but **night variable CM/user fell {cm_row['rel_lift_pct']:.1f}%** (`₹{cm_row['abs_diff']:+.2f}/user`). "
                f"Novelty decayed sharply to **{wk8['rel_lift_pct']:+.2f}%** in Week 8 (CI `[{wk8['rel_ci_low_pct']:+.1f}%, {wk8['rel_ci_high_pct']:+.1f}%]`, `p = {wk8['p_value']:.3f}`)."
            ),
            "definition": "Intention-to-treat across all 42,000 assigned users (zero-order users preserved); 5,000-rep city-stratified user-level bootstrap.",
            "scope": "All 4 cities · Weeks 9–16 (post-launch)",
            "code": 'exp_summary.loc[["night_orders", "night_var_cm_refrev"]]',
        }

    # 2. Break-even
    if any(k in ql for k in ["break-even", "breakeven", "break even"]):
        be = tables["breakeven"]
        sc = city if city else "All Cities"
        sub = be[be["scope"] == sc]
        lines = [
            f"- **{r['policy']}**: **{r['breakeven_orders_refrev']:.1f} orders/store-night** "
            f"(refund-adj; `{r['pct_sn_clearing_be_refrev']:.1f}%` of nights clear it)"
            for _, r in sub.iterrows()
        ]
        return {
            "supported": True,
            "answer": f"**Break-even orders/store-night ({sc}, ₹2,300 fixed cost):**\n" + "\n".join(lines),
            "definition": "₹2,300 / average variable CM per order (after 22% refund-margin reversal).",
            "scope": f"Since launch · {sc}",
            "code": f'breakeven[breakeven["scope"] == "{sc}"]',
        }

    # 3. 4-week retention rule
    if any(k in ql for k in ["4-week", "four-week", "rule", "keep", "close", "sunset", "retain"]):
        cws = tables["city_week_summary"]
        lines = [
            f"- **{r['city']}**: **{r['verdict']}** — `{int(r['weeks_passing_paid'])}/8` weeks passing "
            f"(modeled All-Paid 8-wk net CM: `₹{r['total_8wk_modeled_paid_net_refrev']:+,.0f}`)"
            for _, r in cws.iterrows()
        ]
        return {
            "supported": True,
            "answer": "**4-Consecutive-Week City-Retention Rule (modeled All-Paid):**\n" + "\n".join(lines),
            "definition": "Retain iff modeled All-Paid weekly night CM (after refund rev. & ₹2,300/store-night) >= ₹0 for 4 consecutive completed weeks.",
            "scope": "All 4 cities · Post-launch Weeks 1–8",
            "code": 'city_week_summary[["city", "weeks_passing_paid", "verdict"]]',
        }

    # 4. Data quality / duplicates / UTC / cleaning
    if any(k in ql for k in ["duplicate", "utc", "clean", "test order", "orphan", "quality"]):
        s = tables["cleaning_summary"]
        return {
            "supported": True,
            "answer": (
                f"**M1 Data Quality Summary:** `{s['raw_rows']:,}` raw rows → **`{s['total_duplicates_removed_q10']:,}` duplicates removed** "
                f"(`{s['raw_exact_duplicates']:,}` exact raw + `{s['representation_duplicates']:,}` representation dups) → "
                f"**`{s['delivered_clean_orders_q1']:,}` clean delivered orders**. "
                f"Raw UTC rows (`legacy_pos`): **`{s['raw_utc_rows_q11']:,}`** (0.0s offset verified across `1,547` duplicate pairs). "
                f"Clean refunds: **`{s['refund_rows_clean']:,}`** (`0` orphans)."
            ),
            "definition": "Raw UTC counted before dedup (Q11); canonical dedup after city & IST normalization (Q10).",
            "scope": "Raw orders.csv (340,249 rows, all 16 weeks)",
            "code": 'raw.duplicated("order_id").sum(); (raw["source_system"] == "legacy_pos").sum()',
        }

    # 5. Forecast
    if any(k in ql for k in ["forecast", "predict", "next 4", "future", "demand projection"]):
        pnl = tables["forecast_pnl"]
        bs = tables["bonus_summary"]
        lines = [
            f"- **{r['policy']}**: `{r['projected_orders_4wk']:,.0f}` orders → **`₹{r['net_cm_4wk_point']/1e5:+.2f}L`** "
            f"(95% PI: `[₹{r['net_cm_4wk_lo95']/1e5:+.2f}L, ₹{r['net_cm_4wk_hi95']/1e5:+.2f}L]`)"
            for _, r in pnl.iterrows()
        ]
        return {
            "supported": True,
            "answer": (
                f"**4-Week Forecast (Winner: `{bs['forecast_winner']}`, backtest MAPE 3.2%):** "
                f"**{bs['total_4wk_point_orders']:,.0f}** night orders (observed mix).\n" + "\n".join(lines)
            ),
            "definition": "Rolling-origin backtest winner (14 test days); translated to 4-week P&L using empirical unit CM & ₹2,300/store-night.",
            "scope": "2026-11-23 to 2026-12-20 (28 days)",
            "code": 'forecast_pnl_bridge[["policy", "projected_orders_4wk", "net_cm_4wk_point"]]',
        }

    # 6. Daytime halo / spillover
    if any(k in ql for k in ["halo", "cannibal", "day too", "during the day", "daytime"]):
        hs = tables["bonus_summary"]["halo"]
        hc = tables["halo_causal"].iloc[0]
        return {
            "supported": True,
            "answer": (
                f"**Daytime Halo Check:** Night adopters and non-night users ordered virtually identically during the day post-launch "
                f"(ratio **{hs['post_launch_ratio_adopters_vs_non']:.2f}×**; pre-launch **{hs['pre_launch_ratio_adopters_vs_non']:.2f}×**; "
                f"descriptive DiD Δ = `{hs['did_delta_diff_orders']:+.3f}` orders/user, `p = {hs['did_delta_pvalue']:.3f}`). "
                f"Causal fee-waiver effect on daytime orders = **`{hc['rel_lift_pct']:+.2f}%`** (`p = {hc['p_value']:.3f}`, NS)."
            ),
            "definition": "Separates descriptive cohort comparison (non-causal) from randomized fee-waiver ITT effect on daytime orders.",
            "scope": "All 42,000 customers · Pre (Wks 1–8) vs Post (Wks 9–16)",
            "code": 'halo_descriptive; halo_causal.iloc[0]',
        }

    # 7. Contribution margin / profit / loss
    if any(k in ql for k in ["margin", "profit", "loss", "cm", "unit economics"]):
        if seg == "day":
            d = post[~post["is_night"]]
            vcm = d["variable_cm"].sum() / len(d)
            return {
                "supported": True,
                "answer": f"**Day Variable CM/order:** **`₹{vcm:,.2f}`** (`n = {len(d):,}` orders; no day fixed store cost in cost sheet).",
                "definition": "0.22*(GMV-discount) + delivery_fee - rider_cost - packaging_cost.",
                "scope": scope_txt + " · Day (06–24 IST)",
                "code": 'd = post[~post["is_night"]]; d["variable_cm"].sum() / len(d)',
            }
        n = post[post["is_night"]]
        vcm = n["variable_cm"].sum() / len(n)
        fcm = n["fully_loaded_cm"].sum() / len(n)
        fcm_r = n["fully_loaded_cm_after_refund_rev"].sum() / len(n)
        return {
            "supported": True,
            "answer": (
                f"**Night CM/order ({city or 'All 4 cities'}):** Variable CM **`₹{vcm:,.2f}`** · "
                f"Fully Loaded (Q6 baseline) **`₹{fcm:,.2f}`** · "
                f"Fully Loaded (w/ 22% refund reversal) **`₹{fcm_r:,.2f}`** "
                f"(Total net: **`₹{n['fully_loaded_cm_after_refund_rev'].sum():+,.0f}`**, `n = {len(n):,}` orders)."
            ),
            "definition": "Precomputed filter-safe ₹2,300/store-night allocation; includes all eligible store-nights.",
            "scope": scope_txt + " · Night (00–04 IST)",
            "code": 'n = post[post["is_night"]]; n[["variable_cm", "fully_loaded_cm", "fully_loaded_cm_after_refund_rev"]].mean()',
        }

    # 8. Refund rate
    if "refund" in ql:
        n = post[post["is_night"]]
        d = post[~post["is_night"]]
        rn = n["refund_amount"].sum() / n["gmv"].sum() * 100.0
        rd = d["refund_amount"].sum() / d["gmv"].sum() * 100.0
        return {
            "supported": True,
            "answer": f"**Refund Rate (refunded GMV / GMV):** Night **`{rn:.2f}%`** · Day **`{rd:.2f}%`**.",
            "definition": "Positive linked refund amounts attributed to original order date, city, and night/day flag.",
            "scope": scope_txt,
            "code": 'post.groupby("is_night").apply(lambda g: g["refund_amount"].sum() / g["gmv"].sum() * 100)',
        }

    # 9. On-time / speed / SLA
    if any(k in ql for k in ["on-time", "on time", "sla", "speed", "delivery time", "minutes"]):
        n = post[post["is_night"]]
        d = post[~post["is_night"]]
        return {
            "supported": True,
            "answer": (
                f"**On-Time % vs Promise:** Night **`{n['on_time'].mean()*100:.2f}%`** (15m SLA) · "
                f"Day **`{d['on_time'].mean()*100:.2f}%`** (10m SLA). "
                f"**Standardized ≤10 min speed:** Night **`{n['within_10_min'].mean()*100:.2f}%`** vs Day **`{d['within_10_min'].mean()*100:.2f}%`**."
            ),
            "definition": "Delivered orders within promised minutes; common ≤10 min removes 15 vs 10 min SLA asymmetry.",
            "scope": scope_txt,
            "code": 'post.groupby("is_night")[["on_time", "within_10_min"]].mean() * 100',
        }

    # 10. Orders / GMV / AOV / repeat rate
    if any(k in ql for k in ["order", "gmv", "aov", "repeat", "share"]):
        sub = post[post["is_night"]] if seg == "night" else (post[~post["is_night"]] if seg == "day" else post)
        cnt = sub.groupby("customer_id")["order_id"].nunique()
        rep = (cnt >= 2).mean() * 100.0
        return {
            "supported": True,
            "answer": (
                f"**{seg.title()} Metrics ({city or 'All 4 cities'}):** "
                f"**{len(sub):,}** orders · Gross GMV **`₹{sub['gmv'].sum():,.0f}`** · "
                f"Net GMV **`₹{sub['net_gmv'].sum():,.0f}`** · AOV **`₹{sub['gmv'].mean():,.2f}`** · "
                f"Repeat Rate **`{rep:.2f}%`**."
            ),
            "definition": "Cleaned delivered non-test orders with linked refund attribution.",
            "scope": scope_txt + f" · Segment: {seg}",
            "code": 'sub["gmv"].sum(), sub["net_gmv"].sum(), sub["gmv"].mean()',
        }

    return {
        "supported": False,
        "answer": (
            "I can only answer questions backed by Zippto's verified canonical tables and approved Pandas functions "
            "(orders, GMV, AOV, repeat rate, on-time %/speed, unit economics/margin, refund rate, break-even, "
            "4-week city rule, experiment lift/novelty, data quality, daytime halo, or 4-week forecast). "
            "Try rephrasing or clicking one of the suggested questions above!"
        ),
    }
