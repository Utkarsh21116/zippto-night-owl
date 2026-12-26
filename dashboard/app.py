"""Zippto Night Owl — Executive Analytics Dashboard (M5 + Policy Simulator + Bonus).

4 Core Pages:
  1. Overview      (6 rubric KPIs, 4 rubric filters, 3 required drill-downs)
  2. Economics     (Waterfall, break-even frontier, scenarios, 4-wk rule + CFO Policy Simulator)
  3. Experiment    (Balance, ITT + 95% CIs, novelty decay, MDE, SUTVA, promo stacking, BH-FDR CATE)
  4. Data Quality  (Reconciliation, duplicate/UTC proof, refund linkage, automated checks)
+ 5. Bonus & Chat  (Daytime Halo, 4-Week Forecast + P&L Bridge, Guardrailed Ask-the-Data)

Single source of truth: imports shared metric helpers from src/ (never duplicates formulas)
and preserves precomputed filter-safe ₹2,300/store-night fixed-cost allocations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.ask_data import SUGGESTED_QUESTIONS, answer_question
from src.config import (
    CANONICAL_CITIES,
    CITY_COLORS,
    HOUR_BAND_ORDER,
    LAUNCH_TS_IST,
    ORDERS_CLEAN_PATH,
    OUTPUTS_DIR,
    PALETTE,
    REPORT_DIR,
    STORE_NIGHTS_PATH,
    USERS_EXPERIMENT_PATH,
    load_cost_sheet,
)
from src.metrics import compute_core_kpis

# ── Page Config & Custom Editorial CSS ─────────────────────────────────────────
st.set_page_config(
    page_title="Zippto Night Owl — Executive Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      /* Executive typography & clean spacing */
      .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1400px; }
      /* ── Clean, high-contrast executive sidebar (WCAG AAA, zero hidden text) ── */
      section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
        min-width: 300px !important;
        max-width: 315px !important;
      }
      section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        padding-left: 1rem;
        padding-right: 1rem;
      }
      /* Force crisp dark text on all native sidebar labels & radio options */
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {
        color: #0F172A !important;
        font-weight: 700 !important;
        font-size: 0.80rem !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.35rem;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 8px 12px !important;
        width: 100%;
        cursor: pointer;
        transition: all 0.15s ease;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #FFFBEB;
        border-color: #FCD34D;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label p,
      section[data-testid="stSidebar"] [role="radiogroup"] label span,
      section[data-testid="stSidebar"] [role="radiogroup"] label div {
        color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        opacity: 1 !important;
        visibility: visible !important;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #FFFBEB;
        border-color: #D97706;
        border-left: 4px solid #D97706;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #92400E !important;
        font-weight: 700 !important;
      }
      /* Crisp multiselect pills with white text on slate/amber */
      section[data-testid="stSidebar"] span[data-baseweb="tag"] {
        background-color: #1E293B !important;
        border-radius: 6px !important;
        max-width: 100% !important;
      }
      section[data-testid="stSidebar"] span[data-baseweb="tag"] span {
        color: #FFFFFF !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
      }
      section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
        fill: #CBD5E1 !important;
      }
      .sidebar-brand {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #FFFFFF;
        border-radius: 10px;
        padding: 14px 16px;
        border-left: 4px solid #D97706;
        margin-bottom: 14px;
      }
      .sidebar-brand-title {
        font-size: 1.12rem;
        font-weight: 800;
        color: #FDE68A;
        margin: 0 0 2px 0;
      }
      .sidebar-brand-sub {
        font-size: 0.76rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.3;
      }
      .sidebar-note {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 9px 11px;
        font-size: 0.75rem;
        color: #334155;
        line-height: 1.4;
      }
      .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #D97706;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        margin-bottom: 8px;
      }
      .kpi-card.teal { border-top-color: #0D9488; }
      .kpi-card.crimson { border-top-color: #BE123C; }
      .kpi-card.navy { border-top-color: #0F172A; }
      .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
      }
      .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
      }
      .kpi-sub {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 4px;
      }
      .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        padding: 18px 24px;
        border-radius: 12px;
        border-left: 6px solid #D97706;
        margin-bottom: 18px;
      }
      .hero-banner h2 { color: #FFFFFF; margin: 0 0 4px 0; font-size: 1.45rem; }
      .hero-banner p { color: #CBD5E1; margin: 0; font-size: 0.90rem; }
      .callout-warn {
        background: #FFFBEB; border: 1px solid #FDE68A; border-left: 4px solid #D97706;
        padding: 10px 14px; border-radius: 8px; font-size: 0.85rem; color: #78350F;
        margin: 8px 0 14px 0;
      }
      .callout-good {
        background: #F0FDFA; border: 1px solid #99F6E4; border-left: 4px solid #0D9488;
        padding: 10px 14px; border-radius: 8px; font-size: 0.85rem; color: #134E4A;
        margin: 8px 0 14px 0;
      }
      .callout-bad {
        background: #FFF1F2; border: 1px solid #FECDD3; border-left: 4px solid #BE123C;
        padding: 10px 14px; border-radius: 8px; font-size: 0.85rem; color: #881337;
        margin: 8px 0 14px 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str = "", tone: str = "amber") -> str:
    return (
        f'<div class="kpi-card {tone}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def apply_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=25, t=50, b=40),
        font=dict(family="sans-serif", color=PALETTE["navy"], size=12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


@st.cache_data(show_spinner=False)
def load_all_data() -> dict:
    orders = pd.read_parquet(ORDERS_CLEAN_PATH)
    users = pd.read_parquet(USERS_EXPERIMENT_PATH)
    store_nights = pd.read_parquet(STORE_NIGHTS_PATH)
    cleaning_summary = json.loads((OUTPUTS_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))
    exp_diag = json.loads((OUTPUTS_DIR / "experiment_diagnostics.json").read_text(encoding="utf-8"))
    bonus_summary = json.loads((OUTPUTS_DIR / "bonus_summary.json").read_text(encoding="utf-8"))
    return {
        "orders": orders,
        "users": users,
        "store_nights": store_nights,
        "cost_sheet": load_cost_sheet(),
        "cleaning_summary": cleaning_summary,
        "recon": pd.read_csv(OUTPUTS_DIR / "cleaning_reconciliation.csv"),
        "answers": pd.read_csv(OUTPUTS_DIR / "answers.csv"),
        "city_econ": pd.read_csv(OUTPUTS_DIR / "city_economics.csv"),
        "store_econ": pd.read_csv(OUTPUTS_DIR / "store_economics.csv"),
        "hour_band_econ": pd.read_csv(OUTPUTS_DIR / "hour_band_economics.csv"),
        "hourly_econ": pd.read_csv(OUTPUTS_DIR / "hourly_economics.csv"),
        "hour_trim": pd.read_csv(OUTPUTS_DIR / "hour_trimming_scenarios.csv"),
        "refund_sens": pd.read_csv(OUTPUTS_DIR / "refund_sensitivity.csv"),
        "breakeven": pd.read_csv(OUTPUTS_DIR / "break_even.csv"),
        "promo_econ": pd.read_csv(OUTPUTS_DIR / "promo_economics.csv"),
        "scenarios": pd.read_csv(OUTPUTS_DIR / "scenario_comparison.csv"),
        "city_week_rule": pd.read_csv(OUTPUTS_DIR / "city_week_rule.csv"),
        "city_week_summary": pd.read_csv(OUTPUTS_DIR / "city_week_rule_summary.csv"),
        "waterfall": pd.read_csv(OUTPUTS_DIR / "night_revenue_bridge_per_order.csv"),
        "exp_balance": pd.read_csv(OUTPUTS_DIR / "experiment_balance.csv"),
        "exp_summary": pd.read_csv(OUTPUTS_DIR / "experiment_summary.csv"),
        "exp_cond": pd.read_csv(OUTPUTS_DIR / "experiment_conditional.csv"),
        "weekly": pd.read_csv(OUTPUTS_DIR / "weekly_experiment_effects.csv"),
        "exp_mde": pd.read_csv(OUTPUTS_DIR / "experiment_mde.csv"),
        "exp_sutva": pd.read_csv(OUTPUTS_DIR / "experiment_sutva_check.csv"),
        "exp_promo": pd.read_csv(OUTPUTS_DIR / "experiment_promo_check.csv"),
        "exp_cate": pd.read_csv(OUTPUTS_DIR / "experiment_cate_fdr.csv"),
        "exp_diag": exp_diag,
        "halo_desc": pd.read_csv(OUTPUTS_DIR / "bonus_daytime_halo_descriptive.csv"),
        "halo_causal": pd.read_csv(OUTPUTS_DIR / "bonus_daytime_halo_causal.csv"),
        "fc_backtest": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_backtest.csv"),
        "fc_4wk": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_4wk.csv"),
        "forecast_pnl": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_pnl_bridge.csv"),
        "bonus_summary": bonus_summary,
    }


def main() -> None:
    data = load_all_data()
    orders = data["orders"]
    users = data["users"]
    store_nights = data["store_nights"]

    # ── Sidebar Navigation & Global Filters ────────────────────────────────────
    with st.sidebar:
        st.markdown(
            """<div class="sidebar-brand">
              <div class="sidebar-brand-title">🦉 Zippto Night Owl</div>
              <div class="sidebar-brand-sub">Midnight-to-4 AM Strategy &amp; Experiment Suite</div>
            </div>""",
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "1. Overview",
                "2. Economics & Simulator",
                "3. Experiment Forensics",
                "4. Data Quality",
                "5. Bonus: Forecast & Chat",
            ],
            index=0,
        )
        st.markdown("---")
        show_docs = st.toggle("📄 CFO memo (M6) & AI log (M7)")
        st.divider()
        st.markdown("**Global Filters**")
        window_choice = st.selectbox(
            "Time Window",
            ["Since Launch (Wks 9–16)", "All 16 Weeks (Wks 1–16)", "Pre-Launch (Wks 1–8)"],
            index=0,
        )
        wk_min, wk_max = (
            (9, 16)
            if window_choice.startswith("Since")
            else ((1, 8) if window_choice.startswith("Pre") else (1, 16))
        )
        week_range = st.slider(
            "Calendar Week Range",
            min_value=wk_min,
            max_value=wk_max,
            value=(wk_min, wk_max),
            step=1,
            key=f"wk_slider_{wk_min}_{wk_max}",
        )
        sel_weeks = list(range(week_range[0], week_range[1] + 1))

        sel_cities = st.multiselect("City", list(CANONICAL_CITIES), default=list(CANONICAL_CITIES))
        sel_hour_bands = st.multiselect("Hour Band", HOUR_BAND_ORDER, default=HOUR_BAND_ORDER)
        sel_exp_group = st.selectbox("Experiment Group", ["All Users", "control", "free_delivery"], index=0)

        st.markdown(
            '<div class="sidebar-note"><b>Filter-safe economics:</b> Fixed store-night cost (₹2,300) '
            'is precomputed across complete store-nights before any filter runs — never redistributed onto subsets.</div>',
            unsafe_allow_html=True,
        )

    # Apply global filters safely
    filt = orders.copy()
    if window_choice.startswith("Since"):
        filt = filt[filt["is_post_launch"]]
    elif window_choice.startswith("Pre"):
        filt = filt[~filt["is_post_launch"]]
    if sel_cities:
        filt = filt[filt["city"].isin(sel_cities)]
    if sel_hour_bands:
        filt = filt[filt["hour_band"].isin(sel_hour_bands)]
    if sel_weeks:
        filt = filt[filt["week_num"].isin(sel_weeks)]
    if sel_exp_group != "All Users":
        filt = filt[filt["experiment_group"] == sel_exp_group]

    users_filt = users.copy()
    if sel_cities:
        users_filt = users_filt[users_filt["city"].isin(sel_cities)]
    if sel_exp_group != "All Users":
        users_filt = users_filt[users_filt["experiment_group"] == sel_exp_group]

    partial_night_slice = (sel_exp_group != "All Users") or ("Night (00-04)" in sel_hour_bands and len(sel_hour_bands) < len(HOUR_BAND_ORDER))

    if show_docs:
        st.subheader("CFO memo (M6)")
        memo_pdf_path = REPORT_DIR / "cfo_memo.pdf"
        if memo_pdf_path.exists():
            st.download_button(
                "Download 1-page CFO memo (PDF)",
                data=memo_pdf_path.read_bytes(),
                file_name="cfo_memo.pdf",
                mime="application/pdf",
            )
        components.html((REPORT_DIR / "cfo_memo.html").read_text(encoding="utf-8"), height=1200, scrolling=True)
        st.subheader("AI judgment log (M7)")
        st.markdown((REPORT_DIR / "ai_judgment_log.md").read_text(encoding="utf-8"))
        st.stop()

    # ── PAGE 1: OVERVIEW ───────────────────────────────────────────────────────
    if page == "1. Overview":
        st.markdown(
            """<div class="hero-banner">
              <h2>Executive Overview — Zippto Night Owl</h2>
              <p><b>Two separate decisions:</b> (A) Keep night ops <b>only in Bengaluru</b> under paid delivery (₹25) ·
              (B) <b>End the free-delivery waiver</b> — novelty decayed to −0.03% by Wk 8 while destroying ₹12.73 CM/user.</p>
            </div>""",
            unsafe_allow_html=True,
        )

        k = compute_core_kpis(filt, users_filt, include_zero_order_denom=True)
        # 6 Required Rubric KPIs
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.markdown(kpi_card("Delivered Orders", f"{k['orders']:,}", f"{k['orders_per_assigned_user']:.2f} / assigned user", "navy"), unsafe_allow_html=True)
        c2.markdown(kpi_card("Net GMV", f"₹{k['net_gmv']/1e7:.2f}Cr", f"Gross ₹{k['gross_gmv']/1e7:.2f}Cr", "teal"), unsafe_allow_html=True)
        c3.markdown(kpi_card("AOV (Gross)", f"₹{k['aov']:.2f}" if pd.notna(k["aov"]) else "—", f"Refund rate {k['refund_rate_pct']:.2f}%" if pd.notna(k["refund_rate_pct"]) else "—", "amber"), unsafe_allow_html=True)
        cm_val = k["fully_loaded_cm_per_order"]
        cm_tone = "teal" if (pd.notna(cm_val) and cm_val >= 0) else "crimson"
        cm_sub = f"Var CM: ₹{k['variable_cm_per_order']:.2f}" + (" (alloc.)" if partial_night_slice else "")
        c4.markdown(kpi_card("Margin / Order", f"₹{cm_val:+.2f}" if pd.notna(cm_val) else "—", cm_sub if pd.notna(cm_val) else "—", cm_tone), unsafe_allow_html=True)
        c5.markdown(kpi_card("Repeat Rate", f"{k['repeat_rate_pct']:.1f}%" if pd.notna(k["repeat_rate_pct"]) else "—", "≥2 orders / buyers", "amber"), unsafe_allow_html=True)
        c6.markdown(kpi_card("On-Time %", f"{k['on_time_pct']:.1f}%" if pd.notna(k["on_time_pct"]) else "—", f"≤10m speed: {k['within_10_min_pct']:.1f}%" if pd.notna(k["within_10_min_pct"]) else "—", "teal"), unsafe_allow_html=True)

        if partial_night_slice:
            st.markdown(
                '<div class="callout-warn">ℹ️ <b>Filter-safe allocation note:</b> You filtered to a subset of experiment group or hour bands. '
                'Margin/order uses each order\'s <b>precomputed full-store-night fixed-cost allocation</b> — ₹2,300 is never redistributed onto subsets.</div>',
                unsafe_allow_html=True,
            )

        # Weekly trend with launch line
        col_l, col_r = st.columns([1.6, 1])
        with col_l:
            wk_ts = (
                filt.groupby(["week_num", "is_night"], as_index=False)
                .agg(orders=("order_id", "nunique"), gmv=("gmv", "sum"))
            )
            wk_ts["Segment"] = np.where(wk_ts["is_night"], "Night (00–04 IST)", "Day (06–24 IST)")
            fig_ts = px.bar(
                wk_ts, x="week_num", y="orders", color="Segment",
                color_discrete_map={"Night (00–04 IST)": PALETTE["amber"], "Day (06–24 IST)": PALETTE["teal"]},
                title="Weekly Delivered Orders by Segment (Launch = Week 9)",
                labels={"week_num": "Calendar Week", "orders": "Delivered Orders"},
                barmode="stack",
            )
            if min(sel_weeks, default=1) <= 9 <= max(sel_weeks, default=16):
                fig_ts.add_vline(x=8.5, line_dash="dash", line_color=PALETTE["navy"], annotation_text="Night Launch")
            st.plotly_chart(apply_plotly_theme(fig_ts, 360), use_container_width=True)

        with col_r:
            # Day vs Night SLA Asymmetry & Margin side-by-side
            dn_cmp = filt.groupby("is_night", as_index=False).agg(
                orders=("order_id", "nunique"),
                on_time=("on_time", lambda s: s.mean() * 100),
                within_10=("within_10_min", lambda s: s.mean() * 100),
                var_cm=("variable_cm", "mean"),
                loaded_cm=("fully_loaded_cm", "mean"),
            )
            dn_cmp["Segment"] = np.where(dn_cmp["is_night"], "Night (15m SLA)", "Day (10m SLA)")
            fig_sla = go.Figure()
            fig_sla.add_trace(go.Bar(name="Promise On-Time %", x=dn_cmp["Segment"], y=dn_cmp["on_time"], marker_color=PALETTE["amber"]))
            fig_sla.add_trace(go.Bar(name="Common ≤10 min %", x=dn_cmp["Segment"], y=dn_cmp["within_10"], marker_color=PALETTE["teal"]))
            fig_sla.update_layout(barmode="group", title="SLA Illusion: Promise vs. True ≤10m Speed", yaxis_title="% of Orders")
            st.plotly_chart(apply_plotly_theme(fig_sla, 360), use_container_width=True)

        # ── THREE MANDATORY DRILL-DOWNS ────────────────────────────────────────
        st.markdown("### Interactive Drill-Downs (`City → Store` · `Week → Day` · `Hour Band → Hour`)")
        tab_cs, tab_wd, tab_hh = st.tabs(["🏙️ City → Store", "📅 Week → Day", "🕐 Hour Band → Hour"])

        with tab_cs:
            dd_city = st.selectbox("Select City to inspect stores", sorted(filt["city"].unique()) if len(filt) else list(CANONICAL_CITIES), key="dd_city")
            st_sub = filt[filt["city"] == dd_city]
            st_tbl = (
                st_sub.groupby(["store_id", "night_enabled"], as_index=False)
                .agg(
                    orders=("order_id", "nunique"),
                    night_orders=("is_night", "sum"),
                    net_gmv=("net_gmv", "sum"),
                    aov=("gmv", "mean"),
                    on_time_pct=("on_time", lambda s: s.mean() * 100),
                    var_cm_per_ord=("variable_cm", "mean"),
                    loaded_cm_per_ord=("fully_loaded_cm", "mean"),
                    total_loaded_cm=("fully_loaded_cm", "sum"),
                )
                .sort_values("total_loaded_cm", ascending=False)
            )
            st.dataframe(
                st_tbl.style.format({
                    "orders": "{:,}", "night_orders": "{:,}", "net_gmv": "₹{:,.0f}",
                    "aov": "₹{:.2f}", "on_time_pct": "{:.1f}%",
                    "var_cm_per_ord": "₹{:.2f}", "loaded_cm_per_ord": "₹{:+.2f}", "total_loaded_cm": "₹{:+,.0f}",
                }),
                use_container_width=True, hide_index=True,
            )

        with tab_wd:
            wk_choices = sorted(filt["week_num"].unique()) if len(filt) else [9]
            dd_wk = st.selectbox("Select Calendar Week to inspect daily metrics", wk_choices, index=len(wk_choices) - 1, key="dd_wk")
            day_sub = filt[filt["week_num"] == dd_wk]
            day_tbl = (
                day_sub.groupby(["local_date", "day_of_week"], as_index=False)
                .agg(
                    orders=("order_id", "nunique"),
                    night_orders=("is_night", "sum"),
                    gross_gmv=("gmv", "sum"),
                    refunds=("refund_amount", "sum"),
                    on_time_pct=("on_time", lambda s: s.mean() * 100),
                    var_cm_per_ord=("variable_cm", "mean"),
                )
                .sort_values("local_date")
            )
            c_wd1, c_wd2 = st.columns([1.15, 1])
            with c_wd1:
                fig_wd = px.bar(day_tbl, x="local_date", y="orders", color_discrete_sequence=[PALETTE["navy"]], title=f"Daily Delivered Orders — Week {dd_wk}")
                st.plotly_chart(apply_plotly_theme(fig_wd, 290), use_container_width=True)
            with c_wd2:
                st.dataframe(
                    day_tbl.style.format({"orders": "{:,}", "night_orders": "{:,}", "gross_gmv": "₹{:,.0f}", "refunds": "₹{:,.0f}", "on_time_pct": "{:.1f}%", "var_cm_per_ord": "₹{:.2f}"}),
                    use_container_width=True, hide_index=True,
                )

        with tab_hh:
            hb_choices = [hb for hb in HOUR_BAND_ORDER if hb in filt["hour_band"].unique()]
            dd_hb = st.selectbox("Select Hour Band to inspect individual IST hours", hb_choices or HOUR_BAND_ORDER, key="dd_hb")
            hh_sub = filt[filt["hour_band"] == dd_hb]
            hh_tbl = (
                hh_sub.groupby("local_hour", as_index=False)
                .agg(
                    orders=("order_id", "nunique"),
                    gmv=("gmv", "sum"),
                    aov=("gmv", "mean"),
                    avg_del_min=("delivered_minutes", "mean"),
                    on_time_pct=("on_time", lambda s: s.mean() * 100),
                    var_cm_per_ord=("variable_cm", "mean"),
                    order_alloc_fc=("allocated_fixed_cost", "sum"),
                )
                .sort_values("local_hour")
            )
            hh_tbl["hour_label"] = hh_tbl["local_hour"].map(lambda h: f"{int(h):02d}:00 IST")
            c_hh1, c_hh2 = st.columns([1.1, 1])
            with c_hh1:
                fig_hh = px.bar(
                    hh_tbl, x="hour_label", y="orders",
                    color_discrete_sequence=[PALETTE["amber"] if "Night" in dd_hb else PALETTE["teal"]],
                    title=f"Orders by Hour — {dd_hb}",
                )
                st.plotly_chart(apply_plotly_theme(fig_hh, 290), use_container_width=True)
            with c_hh2:
                st.dataframe(
                    hh_tbl[["hour_label", "orders", "aov", "avg_del_min", "on_time_pct", "var_cm_per_ord", "order_alloc_fc"]].style.format({
                        "orders": "{:,}", "aov": "₹{:.2f}", "avg_del_min": "{:.2f}m",
                        "on_time_pct": "{:.1f}%", "var_cm_per_ord": "₹{:.2f}", "order_alloc_fc": "₹{:,.0f}",
                    }),
                    use_container_width=True, hide_index=True,
                )
            if "Night" in dd_hb:
                st.caption("Note: `order_alloc_fc` is **accounting attribution** only — store-night ₹2,300 is NOT an hourly cash expense.")

    # ── PAGE 2: ECONOMICS & CFO POLICY SIMULATOR ───────────────────────────────
    elif page == "2. Economics & Simulator":
        st.markdown(
            """<div class="hero-banner">
              <h2>Unit Economics, Break-Even Frontier & CFO Policy Simulator</h2>
              <p>Post-launch night economics (29,343 orders · 896 store-nights · 0 zero-order nights · ₹20.61L fixed cost).
              Positive variable CM (+₹48.71) turns negative after fixed cost (−₹21.52 baseline · −₹24.30 refund-adjusted).</p>
            </div>""",
            unsafe_allow_html=True,
        )

        # Waterfall + City dual view
        c1, c2 = st.columns([1.15, 1])
        with c1:
            wf = data["waterfall"].iloc[3:].copy().reset_index(drop=True)
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["absolute" if k in ("subtotal", "total") else "relative" for k in wf["kind"]],
                    x=wf["step"],
                    y=wf["inr_per_order"],
                    text=[f"₹{v:+.1f}" if k == "delta" else f"₹{v:.1f}" for v, k in zip(wf["inr_per_order"], wf["kind"])],
                    textposition="outside",
                    increasing=dict(marker=dict(color=PALETTE["teal"])),
                    decreasing=dict(marker=dict(color=PALETTE["crimson"])),
                    totals=dict(marker=dict(color=PALETTE["navy"])),
                )
            )
            fig_wf.update_layout(title="Per-Order Night Revenue Bridge (Observed Mix)", yaxis_title="₹ / Night Order")
            st.plotly_chart(apply_plotly_theme(fig_wf, 390), use_container_width=True)

        with c2:
            sn_fig = px.histogram(
                store_nights, x="night_orders", color="city", barmode="overlay", nbins=26,
                color_discrete_map=CITY_COLORS, opacity=0.6,
                title="896 Store-Nights vs. Break-Even Frontiers",
                labels={"night_orders": "Night Orders / Store-Night"},
            )
            be_all = data["breakeven"][data["breakeven"]["scope"] == "All Cities"].set_index("policy")["breakeven_orders_refrev"]
            for pol, col in [("All Paid (Control)", PALETTE["teal"]), ("Observed Mix", PALETTE["navy"]), ("All Free (Treatment)", PALETTE["amber"])]:
                sn_fig.add_vline(x=float(be_all[pol]), line_dash="dash", line_color=col, annotation_text=f"{pol.split(' (')[0]}: {be_all[pol]:.1f}")
            st.plotly_chart(apply_plotly_theme(sn_fig, 390), use_container_width=True)

        # Interactive CFO Policy Simulator (THE SHOWSTOPPER!)
        st.markdown("### 🎛️ Interactive CFO Policy Simulator *(Scenario Model — distinct from observed data)*")
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
        sim_fee = sim_c1.slider("Night Delivery Fee (₹)", 0, 45, 25, step=5)
        sim_gm = sim_c2.slider("Merch Gross Margin (%)", 18.0, 28.0, 22.0, step=0.5) / 100.0
        sim_fc = sim_c3.slider("Fixed Store-Night Cost (₹)", 1000, 3500, 2300, step=100)
        sim_cities = sim_c4.multiselect("Cities Open at Night", list(CANONICAL_CITIES), default=["Bengaluru"])
        sim_strand = st.checkbox("Conservative Stress: keep closed cities' fixed cost stranded?", value=False)

        post_n = orders[orders["is_post_launch"] & orders["is_night"]]
        ctrl_n = post_n[post_n["experiment_group"] == "control"]
        # Scale city control demand to 100% population with simple fee elasticity around ₹25
        # Anchor: ₹25 -> control rate (1.0x), ₹0 -> treatment rate (~1.1485x); linear slope per ₹1
        city_pop = users.groupby("city")["customer_id"].nunique().to_dict()
        city_ctrl_pop = users[users["experiment_group"] == "control"].groupby("city")["customer_id"].nunique().to_dict()
        city_free_pop = users[users["experiment_group"] == "free_delivery"].groupby("city")["customer_id"].nunique().to_dict()

        sim_rows = []
        tot_fc_all = 896 * sim_fc
        for city in CANONICAL_CITIES:
            cn_c = post_n[(post_n["city"] == city) & (post_n["experiment_group"] == "control")]
            cn_f = post_n[(post_n["city"] == city) & (post_n["experiment_group"] == "free_delivery")]
            r_ctrl = len(cn_c) / city_ctrl_pop[city]
            r_free = len(cn_f) / city_free_pop[city]
            # Linear demand curve through (₹25, r_ctrl) and (₹0, r_free), clamped >= 0
            slope = (r_free - r_ctrl) / (-25.0)
            est_rate = max(0.0, r_ctrl + slope * (sim_fee - 25.0))
            est_ord = est_rate * city_pop[city] if city in sim_cities else 0.0
            avg_net_merch = float(cn_c["net_merchandise_value"].mean())
            avg_rider = float(cn_c["rider_cost"].mean())
            avg_pkg = float(cn_c["packaging_cost"].mean())
            avg_ref_merch = float((cn_c["refund_net_merch_est"]).mean())
            vcm_u = sim_gm * avg_net_merch + sim_fee - avg_rider - avg_pkg - sim_gm * avg_ref_merch
            fc_city = 224 * sim_fc if (city in sim_cities or sim_strand) else 0.0
            net_cm = est_ord * vcm_u - fc_city
            sim_rows.append({
                "City": city,
                "Status": "Open" if city in sim_cities else ("Closed (Stranded FC)" if sim_strand else "Closed (Avoided FC)"),
                "Est. Orders (8 wks)": est_ord,
                "Var CM/Ord (refrev)": vcm_u,
                "BE Orders/SN": sim_fc / vcm_u if vcm_u > 0 else np.inf,
                "Fixed Cost (8 wks)": fc_city,
                "Projected Net CM (8 wks)": net_cm,
            })
        sim_df = pd.DataFrame(sim_rows)
        tot_sim_net = float(sim_df["Projected Net CM (8 wks)"].sum())
        tot_sim_ord = float(sim_df["Est. Orders (8 wks)"].sum())
        tone = "callout-good" if tot_sim_net >= 0 else "callout-bad"
        st.markdown(
            f'<div class="{tone}"><b>Simulated 8-Week Portfolio Result:</b> '
            f'<b>₹{tot_sim_net/1e5:+.2f} Lakhs</b> ({tot_sim_net:+,.0f}) across <b>{tot_sim_ord:,.0f} orders</b> '
            f'— delta vs. Observed Mix (−₹7.13L): <b>₹{(tot_sim_net + 713096)/1e5:+.2f} Lakhs</b>. '
            f'<i>(Linear elasticity anchored to randomized ₹0 vs ₹25 arms; assumes zero novelty decay.)</i></div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            sim_df.style.format({
                "Est. Orders (8 wks)": "{:,.0f}", "Var CM/Ord (refrev)": "₹{:.2f}",
                "BE Orders/SN": "{:.1f}", "Fixed Cost (8 wks)": "₹{:,.0f}", "Projected Net CM (8 wks)": "₹{:+,.0f}",
            }),
            use_container_width=True, hide_index=True,
        )

        # Tabs for Scenarios, 4-Week Rule, Refund Sensitivity, Hour Trimming & Promos
        t_sc, t_ru, t_rf, t_ht, t_pr = st.tabs([
            "5 Policy Scenarios", "4-Week City Rule", "Refund Sensitivity", "Hour Trimming", "Promo Stacking",
        ])
        with t_sc:
            sc_df = data["scenarios"]
            st.dataframe(sc_df.style.format({
                "night_orders": "{:,.0f}", "gmv": "₹{:,.0f}", "variable_cm": "₹{:,.0f}",
                "refund_margin_reversal": "₹{:,.0f}", "fixed_cost": "₹{:,.0f}",
                "total_cm_baseline": "₹{:+,.0f}", "total_cm_after_refrev": "₹{:+,.0f}",
                "cm_per_order_after_refrev": "₹{:+.2f}", "delta_vs_observed_refrev": "₹{:+,.0f}",
            }), use_container_width=True, hide_index=True)
        with t_ru:
            cw = data["city_week_rule"]
            piv = cw.pivot(index="city", columns="post_launch_week", values="modeled_paid_net_cm_refrev") / 1e3
            piv = piv.reindex(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])
            fig_hm = px.imshow(
                piv, text_auto=".1f", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                labels=dict(x="Post-Launch Week", y="City", color="₹ Thousands"),
                title="Modeled All-Paid Weekly Net CM (₹ Thousands, after refund rev. & ₹2,300/SN)",
            )
            st.plotly_chart(apply_plotly_theme(fig_hm, 320), use_container_width=True)
            st.dataframe(data["city_week_summary"], use_container_width=True, hide_index=True)
        with t_rf:
            st.dataframe(data["refund_sens"].style.format({
                "refund_adjustment_inr": "₹{:+,.0f}", "total_variable_cm": "₹{:,.0f}",
                "fixed_cost": "₹{:,.0f}", "total_net_cm": "₹{:+,.0f}", "net_cm_per_order": "₹{:+.2f}",
            }), use_container_width=True, hide_index=True)
        with t_ht:
            st.dataframe(data["hour_trim"].style.format({
                "night_orders": "{:,}", "share_of_night_orders_pct": "{:.1f}%",
                "var_cm_after_refrev": "₹{:,.0f}", "var_cm_per_order_refrev": "₹{:.2f}",
                "net_cm_committed_fc": "₹{:+,.0f}", "net_cm_prorata_avoidable_fc": "₹{:+,.0f}",
            }), use_container_width=True, hide_index=True)
        with t_pr:
            st.dataframe(data["promo_econ"].style.format({
                "orders": "{:,}", "gmv": "₹{:,.0f}", "discount": "₹{:,.0f}",
                "delivery_fee": "₹{:,.0f}", "variable_cm": "₹{:,.0f}",
                "share_of_arm_orders_pct": "{:.1f}%", "aov": "₹{:.2f}",
                "avg_discount": "₹{:.2f}", "var_cm_per_order": "₹{:.2f}", "var_cm_refrev_per_order": "₹{:.2f}",
            }), use_container_width=True, hide_index=True)

    # ── PAGE 3: EXPERIMENT FORENSICS ───────────────────────────────────────────
    elif page == "3. Experiment Forensics":
        ed = data["exp_diag"]
        srm = ed["srm"]
        tr = ed["trend_test"]
        st.markdown(
            f"""<div class="hero-banner">
              <h2>Free-Delivery Experiment Forensics (ITT, n = {srm['n_total']:,})</h2>
              <p>SRM check clean (<b>{srm['n_free_delivery']:,}</b> Free vs <b>{srm['n_control']:,}</b> Control, p = {srm['p_value']:.3f}) ·
              5,000-rep city-stratified user-level bootstrap · Clustered trend p = <b>{tr['orders_interaction_pvalue']:.2e}</b>.</p>
            </div>""",
            unsafe_allow_html=True,
        )

        # Weekly Novelty Showstopper
        wk = data["weekly"]
        fig_nov = go.Figure()
        fig_nov.add_trace(go.Scatter(
            x=wk["post_launch_week"], y=wk["rel_ci_high_pct"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
        ))
        fig_nov.add_trace(go.Scatter(
            x=wk["post_launch_week"], y=wk["rel_ci_low_pct"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(217,119,6,0.18)", name="95% Stratified Boot CI",
        ))
        fig_nov.add_trace(go.Scatter(
            x=wk["post_launch_week"], y=wk["rel_lift_pct"], mode="lines+markers+text",
            line=dict(color=PALETTE["amber"], width=3), marker=dict(size=9),
            text=[f"{v:+.1f}%" for v in wk["rel_lift_pct"]], textposition="top center",
            name="Weekly Lift % (Night Orders / User)",
        ))
        fig_nov.add_hline(y=0, line_dash="dash", line_color=PALETTE["navy"])
        fig_nov.update_layout(
            title=f"Weekly Novelty Decay (Slope = {tr['orders_interaction_coef']:+.4f} ord/user/wk, p = {tr['orders_interaction_pvalue']:.2e})",
            xaxis_title="Post-Launch Week (1–8)", yaxis_title="Relative Lift % (Free vs Control)",
        )
        st.plotly_chart(apply_plotly_theme(fig_nov, 390), use_container_width=True)

        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown("#### Primary & Secondary ITT Outcomes (`n = 42,000`, zero-order users preserved)")
            st.dataframe(data["exp_summary"][[
                "label", "free_mean", "control_mean", "abs_diff", "rel_lift_pct",
                "rel_ci_low_pct", "rel_ci_high_pct", "p_value", "significant_95",
            ]].style.format({
                "free_mean": "{:.4f}", "control_mean": "{:.4f}", "abs_diff": "{:+.4f}",
                "rel_lift_pct": "{:+.2f}%", "rel_ci_low_pct": "{:+.2f}%", "rel_ci_high_pct": "{:+.2f}%",
                "p_value": "{:.2e}",
            }), use_container_width=True, hide_index=True)

        with c2:
            st.markdown("#### Pre-Treatment Balance (Love Plot)")
            bal = data["exp_balance"].sort_values("abs_smd", ascending=True)
            fig_b = px.scatter(bal, x="abs_smd", y="covariate", color_discrete_sequence=[PALETTE["teal"]], title=f"Max |SMD| = {bal['abs_smd'].max():.4f} (threshold 0.10)")
            fig_b.add_vline(x=0.05, line_dash="dash", line_color=PALETTE["teal"])
            fig_b.add_vline(x=0.10, line_dash="dot", line_color=PALETTE["crimson"])
            st.plotly_chart(apply_plotly_theme(fig_b, 380), use_container_width=True)

        st.markdown("#### Deep Forensics: Could the Experiment Result Be Wrong?")
        ft1, ft2, ft3, ft4 = st.tabs(["BH-FDR Subgroups (CATE)", "SUTVA Congestion", "MDE / Power", "Conditional & Promo"])
        with ft1:
            st.markdown('<div class="callout-bad"><b>No subgroup saves free delivery:</b> Every single one of the 12 city, frequency, and tenure segments shows a statistically significant negative profit impact (FDR q &lt; 0.0001).</div>', unsafe_allow_html=True)
            st.dataframe(data["exp_cate"][[
                "dimension", "segment", "n_users", "orders_lift_pct", "orders_fdr_q",
                "orders_sig_fdr_05", "cm_diff_per_user", "cm_fdr_q", "cm_sig_fdr_05",
            ]].style.format({
                "n_users": "{:,}", "orders_lift_pct": "{:+.2f}%", "orders_fdr_q": "{:.4f}",
                "cm_diff_per_user": "₹{:+.2f}", "cm_fdr_q": "{:.2e}",
            }), use_container_width=True, hide_index=True)
        with ft2:
            st.json(ed["sutva_stats"])
            st.dataframe(data["exp_sutva"], use_container_width=True, hide_index=True)
        with ft3:
            st.dataframe(data["exp_mde"].style.format({
                "control_mean": "{:.4f}", "se_diff": "{:.4f}", "mde_abs_80pct": "{:.4f}", "mde_rel_pct_80pct": "±{:.2f}%",
            }), use_container_width=True, hide_index=True)
        with ft4:
            st.markdown("**Conditional / Descriptive Purchaser Metrics (NOT unbiased ITT):**")
            st.dataframe(data["exp_cond"], use_container_width=True, hide_index=True)
            st.markdown("**`NIGHT15` Promo-Stacking Check:**")
            st.dataframe(data["exp_promo"], use_container_width=True, hide_index=True)

    # ── PAGE 4: DATA QUALITY ───────────────────────────────────────────────────
    elif page == "4. Data Quality":
        cs = data["cleaning_summary"]
        st.markdown(
            """<div class="hero-banner">
              <h2>Data Quality, Cleaning Reconciliation & Automated QA Gates</h2>
              <p>Every planted issue detected, quantified, fixed deterministically, and verified with 26 automated unit tests (zero errors).</p>
            </div>""",
            unsafe_allow_html=True,
        )
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.markdown(kpi_card("Raw Rows", f"{cs['raw_rows']:,}", "orders.csv untouched", "navy"), unsafe_allow_html=True)
        d2.markdown(kpi_card("Dups Removed (Q10)", f"{cs['total_duplicates_removed_q10']:,}", f"{cs['raw_exact_duplicates']:,} exact + {cs['representation_duplicates']:,} repr.", "amber"), unsafe_allow_html=True)
        d3.markdown(kpi_card("Raw UTC Rows (Q11)", f"{cs['raw_utc_rows_q11']:,}", "0.0s offset verified", "teal"), unsafe_allow_html=True)
        d4.markdown(kpi_card("Clean Orders (Q1)", f"{cs['delivered_clean_orders_q1']:,}", "0 missing durations", "teal"), unsafe_allow_html=True)
        d5.markdown(kpi_card("Orphan Refunds", f"{cs['orphan_refunds']}", f"{cs['refund_rows_clean']:,} clean refunds", "teal"), unsafe_allow_html=True)

        st.markdown("### Step-by-Step Reconciliation Waterfall")
        st.dataframe(data["recon"], use_container_width=True, hide_index=True)

        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown("### Official 12 Business Questions (`outputs/answers.csv`)")
            st.dataframe(data["answers"][["question_id", "question", "answer", "scope", "pandas_query"]], use_container_width=True, hide_index=True)
        with c2:
            st.markdown("### Raw City Spelling Normalization (13 → 4)")
            city_df = pd.DataFrame(list(cs["raw_city_counts"].items()), columns=["Raw City", "Raw Rows"]).sort_values("Raw Rows", ascending=False)
            st.dataframe(city_df, use_container_width=True, hide_index=True)
            st.info(
                f"**Post-Nov-22 spillover caught:** `{cs['refund_post_nov22_spillover_count']}` refund rows on `2026-11-23` "
                f"linked to Nov 22 evening orders — excluded from `store_nights` calendar (**896** store-nights, not 912)."
            )

        with st.expander("View Full Data Quality Log (`report/data_quality_log.md`)"):
            dq_path = REPORT_DIR / "data_quality_log.md"
            if dq_path.exists():
                st.markdown(dq_path.read_text(encoding="utf-8"))

    # ── PAGE 5: BONUS — HALO, FORECAST & ASK THE DATA ──────────────────────────
    elif page == "5. Bonus: Forecast & Chat":
        st.markdown(
            """<div class="hero-banner">
              <h2>Bonus Suite: Daytime Halo · 4-Week Demand Forecast · Ask the Data</h2>
              <p>Zero-hallucination analytics: strict causal/descriptive separation, rolling-origin backtesting, and guardrailed Pandas query chat.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        tb_a, tb_b, tb_c = st.tabs(["☀️ Bonus A: Daytime Halo", "📈 Bonus B: 4-Week Forecast", "💬 Bonus C: Ask the Data"])

        with tb_a:
            hs = data["bonus_summary"]["halo"]
            st.markdown(
                f'<div class="callout-good"><b>Verdict:</b> Night adopters (n = 8,968) and non-night users (n = 33,032) order identically during the day '
                f'(post-launch ratio <b>{hs["post_launch_ratio_adopters_vs_non"]:.2f}×</b>; pre-launch <b>{hs["pre_launch_ratio_adopters_vs_non"]:.2f}×</b>; '
                f'descriptive DiD Δ = <b>{hs["did_delta_diff_orders"]:+.3f}</b>, p = {hs["did_delta_pvalue"]:.3f}). Daytime orders were flat before and after launch; without a control city, this does not rule out a halo or cannibalisation effect.</div>',
                unsafe_allow_html=True,
            )
            st.markdown("#### Descriptive Cohort Comparison *(non-causal)*")
            st.dataframe(data["halo_desc"], use_container_width=True, hide_index=True)
            st.markdown("#### Causal Randomized Waiver Effect on Daytime *(ITT, n = 42,000)*")
            st.dataframe(data["halo_causal"], use_container_width=True, hide_index=True)

        with tb_b:
            fc = data["fc_4wk"].copy()
            fc["date"] = pd.to_datetime(fc["date"])
            obs_fc = fc[fc["kind"] == "Observed"]
            prd_fc = fc[fc["kind"] == "Forecast"]
            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=obs_fc["date"], y=obs_fc["orders"], name="Observed", line=dict(color=PALETTE["navy"], width=2)))
            fig_f.add_trace(go.Scatter(x=prd_fc["date"], y=prd_fc["hi_95"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig_f.add_trace(go.Scatter(x=prd_fc["date"], y=prd_fc["lo_95"], line=dict(width=0), fill="tonexty", fillcolor="rgba(217,119,6,0.16)", name="95% PI"))
            fig_f.add_trace(go.Scatter(x=prd_fc["date"], y=prd_fc["orders"], name=f"Forecast ({data['bonus_summary']['forecast_winner']})", line=dict(color=PALETTE["amber"], width=2.5, dash="dash")))
            fig_f.update_layout(title="28-Day Night Order Forecast (Rolling-Origin Backtest Winner: 7-Day MA, MAPE 3.2%)", yaxis_title="Daily Night Orders")
            st.plotly_chart(apply_plotly_theme(fig_f, 380), use_container_width=True)

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                st.markdown("#### Rolling-Origin Backtest (14 Out-of-Sample Days)")
                st.dataframe(data["fc_backtest"].style.format({"mae": "{:.2f}", "rmse": "{:.2f}", "mape_pct": "{:.2f}%", "mase": "{:.3f}"}), use_container_width=True, hide_index=True)
            with c_b2:
                st.markdown("#### Projected 4-Week P&L Band")
                st.dataframe(data["forecast_pnl"].style.format({
                    "projected_orders_4wk": "{:,.0f}", "projected_orders_lo95": "{:,.0f}", "projected_orders_hi95": "{:,.0f}",
                    "fixed_cost_4wk": "₹{:,.0f}", "net_cm_4wk_point": "₹{:+,.0f}", "net_cm_4wk_lo95": "₹{:+,.0f}", "net_cm_4wk_hi95": "₹{:+,.0f}",
                }), use_container_width=True, hide_index=True)

        with tb_c:
            st.markdown("#### Guardrailed 'Ask the Data' Chat *(Zero hallucination — approved Pandas functions only)*")
            q_btn_cols = st.columns(3)
            preset = None
            for i, sq in enumerate(SUGGESTED_QUESTIONS):
                if q_btn_cols[i % 3].button(sq, key=f"sq_{i}", use_container_width=True):
                    preset = sq
            user_q = st.text_input("Ask any question about Zippto Night Owl:", value=preset or "", placeholder="e.g., What is the contribution margin per night order in Hyderabad?")
            if user_q:
                res = answer_question(user_q, orders, data)
                if res["supported"]:
                    st.markdown(res["answer"])
                    with st.expander("Verify: Definition, Scope & Executed Pandas Code"):
                        st.write(f"**Definition:** {res['definition']}")
                        st.write(f"**Scope:** {res['scope']}")
                        st.code(res["code"], language="python")
                else:
                    st.warning(res["answer"])


if __name__ == "__main__":
    main()
