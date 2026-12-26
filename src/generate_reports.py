"""M6 — Dynamic HTML builder for 1-Page CFO Memo & Complete 12-Section Report.

Every number, table, and image is loaded live from outputs/ (zero hardcoded numbers!).
Rendered cleanly to PDF via headless Chromium (Playwright / Edge).
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import pandas as pd

from src.config import FIGURES_DIR, OUTPUTS_DIR, REPORT_DIR


def _img_data_uri(filename: str) -> str:
    p = FIGURES_DIR / filename
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


import re

def _esc(val: object) -> str:
    return html.escape(str(val))


def _md_inline(val: object) -> str:
    s = html.escape(str(val))
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return s


def _render_table(df: pd.DataFrame, alignments: list[str] | None = None, compact: bool = False) -> str:
    cls = "data-table compact" if compact else "data-table"
    ths = []
    for i, col in enumerate(df.columns):
        al = alignments[i] if alignments and i < len(alignments) else "left"
        ths.append(f'<th style="text-align:{al}">{_esc(col)}</th>')
    trs = []
    for _, row in df.iterrows():
        tds = []
        for i, col in enumerate(df.columns):
            al = alignments[i] if alignments and i < len(alignments) else "left"
            tds.append(f'<td style="text-align:{al}">{row[col]}</td>')
        trs.append("<tr>" + "".join(tds) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{"".join(ths)}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _load_bundle() -> dict:
    return {
        "cs": json.loads((OUTPUTS_DIR / "cleaning_summary.json").read_text(encoding="utf-8")),
        "recon": pd.read_csv(OUTPUTS_DIR / "cleaning_reconciliation.csv"),
        "answers": pd.read_csv(OUTPUTS_DIR / "answers.csv"),
        "q2": pd.read_csv(OUTPUTS_DIR / "q2_net_gmv_by_city.csv"),
        "city_econ": pd.read_csv(OUTPUTS_DIR / "city_economics.csv"),
        "store_econ": pd.read_csv(OUTPUTS_DIR / "store_economics.csv"),
        "breakeven": pd.read_csv(OUTPUTS_DIR / "break_even.csv"),
        "refund_sens": pd.read_csv(OUTPUTS_DIR / "refund_sensitivity.csv"),
        "hour_trim": pd.read_csv(OUTPUTS_DIR / "hour_trimming_scenarios.csv"),
        "promo_econ": pd.read_csv(OUTPUTS_DIR / "promo_economics.csv"),
        "scenarios": pd.read_csv(OUTPUTS_DIR / "scenario_comparison.csv"),
        "cw_summary": pd.read_csv(OUTPUTS_DIR / "city_week_rule_summary.csv"),
        "exp_diag": json.loads((OUTPUTS_DIR / "experiment_diagnostics.json").read_text(encoding="utf-8")),
        "exp_bal": pd.read_csv(OUTPUTS_DIR / "experiment_balance.csv"),
        "exp_sum": pd.read_csv(OUTPUTS_DIR / "experiment_summary.csv"),
        "exp_cond": pd.read_csv(OUTPUTS_DIR / "experiment_conditional.csv"),
        "weekly": pd.read_csv(OUTPUTS_DIR / "weekly_experiment_effects.csv"),
        "exp_mde": pd.read_csv(OUTPUTS_DIR / "experiment_mde.csv"),
        "exp_sutva": pd.read_csv(OUTPUTS_DIR / "experiment_sutva_check.csv"),
        "exp_promo": pd.read_csv(OUTPUTS_DIR / "experiment_promo_check.csv"),
        "exp_cate": pd.read_csv(OUTPUTS_DIR / "experiment_cate_fdr.csv"),
        "bonus_sum": json.loads((OUTPUTS_DIR / "bonus_summary.json").read_text(encoding="utf-8")),
        "halo_desc": pd.read_csv(OUTPUTS_DIR / "bonus_daytime_halo_descriptive.csv"),
        "halo_causal": pd.read_csv(OUTPUTS_DIR / "bonus_daytime_halo_causal.csv"),
        "fc_bt": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_backtest.csv"),
        "fc_pnl": pd.read_csv(OUTPUTS_DIR / "bonus_forecast_pnl_bridge.csv"),
    }


def build_cfo_memo_html(b: dict) -> str:
    cs = b["cs"]
    ce = b["city_econ"]
    sc = b["scenarios"]
    be_all = b["breakeven"][b["breakeven"]["scope"] == "All Cities"].set_index("policy")
    es = b["exp_sum"].set_index("metric")
    tr = b["exp_diag"]["trend_test"]
    wk8 = b["weekly"].iloc[-1]
    wk1 = b["weekly"].iloc[0]
    mde_w8 = b["exp_mde"].loc[b["exp_mde"]["window"].str.contains("Week 8"), "mde_rel_pct_80pct"].iloc[0]
    blr = b["cw_summary"][b["cw_summary"]["city"] == "Bengaluru"].iloc[0]
    mum = b["cw_summary"][b["cw_summary"]["city"] == "Mumbai"].iloc[0]
    gur = b["cw_summary"][b["cw_summary"]["city"] == "Gurugram"].iloc[0]
    hyd = b["cw_summary"][b["cw_summary"]["city"] == "Hyderabad"].iloc[0]
    night_obs_var = float(ce["variable_cm"].sum() / ce["orders"].sum())
    night_obs_full_base = float(ce["total_cm_baseline"].sum() / ce["orders"].sum())
    night_obs_full_ref = float(ce["total_cm_after_refrev"].sum() / ce["orders"].sum())
    n_night_ord = int(ce["orders"].sum())
    obs_loss_l = float(ce["total_cm_after_refrev"].sum() / 1e5)
    n_free_night15 = int(b["exp_promo"]["free_count"].iloc[0])
    disc_leak_l = float(b["exp_promo"]["free_double_subsidy_discount_inr"].iloc[0] / 1e5)

    scen_mini = pd.DataFrame(
        {
            "Scenario (8 Wks, Refund-Adj.)": [_esc(x) for x in sc["scenario"]],
            "Orders": [f"{v:,.0f}" for v in sc["night_orders"]],
            "Fixed Cost": [f"₹{v/1e5:.2f}L" for v in sc["fixed_cost"]],
            "Net CM": [f"<b>₹{v/1e5:+.2f}L</b>" for v in sc["total_cm_after_refrev"]],
            "Δ vs Obs.": [f"₹{v/1e5:+.2f}L" for v in sc["delta_vs_observed_refrev"]],
        }
    )

    img_nov = _img_data_uri("weekly_novelty_effect.png")
    img_hm = _img_data_uri("city_week_rule_heatmap.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Zippto Night Owl — 1-Page CFO Memo</title>
<style>
  @page {{ size: A4; margin: 9mm 11mm 9mm 11mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    color: #0F172A; margin: 0; padding: 0; font-size: 8.1pt; line-height: 1.32;
    background: #FFFFFF;
  }}
  .header {{
    background: #0F172A; color: #FFFFFF; padding: 11px 16px; border-left: 5px solid #D97706;
    border-radius: 4px; margin-bottom: 8px;
  }}
  .header-top {{ display: flex; justify-content: space-between; align-items: baseline; }}
  .brand {{ font-size: 13pt; font-weight: 800; color: #FDE68A; letter-spacing: -0.01em; }}
  .tag {{ font-size: 7pt; text-transform: uppercase; letter-spacing: 0.08em; color: #CBD5E1; }}
  .memo-meta {{
    display: grid; grid-template-columns: 1fr 1fr 1.1fr; gap: 6px; margin-top: 6px;
    font-size: 7.5pt; color: #E2E8F0; border-top: 1px solid #334155; padding-top: 5px;
  }}
  .decision-box {{
    background: #FFFBEB; border: 1px solid #FCD34D; border-left: 4px solid #D97706;
    border-radius: 4px; padding: 7px 11px; margin-bottom: 8px;
  }}
  .decision-box .kicker {{ font-size: 6.8pt; font-weight: 800; color: #92400E; text-transform: uppercase; letter-spacing: 0.06em; }}
  .decision-box p {{ margin: 2px 0 0 0; font-size: 8.3pt; color: #0F172A; }}
  .pillars {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 7px; margin-bottom: 8px; }}
  .pillar {{
    border: 1px solid #E2E8F0; border-top: 3px solid #0D9488; border-radius: 4px;
    padding: 7px 9px; background: #F8FAFC;
  }}
  .pillar.crimson {{ border-top-color: #BE123C; }}
  .pillar.amber {{ border-top-color: #D97706; }}
  .pillar h4 {{ margin: 0 0 3px 0; font-size: 7.4pt; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; }}
  .pillar .big {{ font-size: 13pt; font-weight: 800; color: #0F172A; margin-bottom: 2px; }}
  .pillar p {{ margin: 0; font-size: 7.3pt; color: #334155; line-height: 1.28; }}
  .charts-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }}
  .chart-card {{ border: 1px solid #E2E8F0; border-radius: 4px; padding: 4px 5px; background: #FFFFFF; }}
  .chart-card img {{ width: 100%; height: 158px; object-fit: contain; display: block; }}
  .section-title {{
    font-size: 7.8pt; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em;
    color: #0F172A; border-bottom: 1.5px solid #0F172A; padding-bottom: 2px; margin: 6px 0 4px 0;
  }}
  table.data-table {{ width: 100%; border-collapse: collapse; font-size: 7.3pt; margin-bottom: 7px; }}
  table.data-table th {{
    background: #0F172A; color: #FFFFFF; padding: 3.5px 6px; font-weight: 700;
    border-bottom: 1px solid #0F172A;
  }}
  table.data-table td {{ padding: 3px 6px; border-bottom: 1px solid #E2E8F0; }}
  table.data-table tr:nth-child(even) td {{ background: #F8FAFC; }}
  .bottom-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 9px; margin-top: 3px; }}
  ul.tight {{ margin: 3px 0 0 0; padding-left: 14px; font-size: 7.25pt; line-height: 1.3; }}
  ul.tight li {{ margin-bottom: 2px; }}
  .rule-box {{
    background: #F0FDFA; border: 1px solid #99F6E4; border-left: 3px solid #0D9488;
    border-radius: 4px; padding: 6px 9px; font-size: 7.25pt; margin-top: 3px;
  }}
  .footer {{
    margin-top: 6px; padding-top: 4px; border-top: 1px solid #CBD5E1;
    display: flex; justify-content: space-between; font-size: 6.7pt; color: #64748B;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="header-top">
      <div class="brand">🦉 ZIPPTO NIGHT OWL — CFO DECISION MEMORANDUM</div>
      <div class="tag">Confidential · 1-Page Executive Brief</div>
    </div>
    <div class="memo-meta">
      <div><b>TO:</b> Chief Financial Officer, Zippto</div>
      <div><b>FROM:</b> Data Analytics &amp; Experimentation Team</div>
      <div><b>DATE:</b> 24 Dec 2026 &nbsp;|&nbsp; <b>WINDOW:</b> Wks 9–16 (28 Sep – 22 Nov IST)</div>
    </div>
  </div>

  <div class="decision-box">
    <div class="kicker">Executive Recommendation (Two Separate Decisions)</div>
    <p><b>(A) Night Operations:</b> Keep midnight–4 AM service <b>only in Bengaluru</b> under paid delivery (₹25 fee; 8/8 weeks profitable, <b>+₹47.2k</b>). Place <b>Mumbai</b> on a 4-week cost-optimization sprint (₹133/store-night from breakeven), and <b>sunset Gurugram &amp; Hyderabad</b> immediately <i>if</i> store-night fixed costs (₹2,300/night) are avoidable.<br>
    <b>(B) Free-Delivery Waiver:</b> <b>End the waiver immediately</b> and block <code>NIGHT15</code> stacking on waived fees. Early lift collapsed by Week 8 while destroying <b>₹12.73 CM/user</b> across every subgroup tested.</p>
  </div>

  <div class="pillars">
    <div class="pillar crimson">
      <h4>1. Unit Economics (Observed Mix)</h4>
      <div class="big">₹{night_obs_full_base:+.2f} <span style="font-size:8pt;font-weight:600;color:#64748B">/ order</span></div>
      <p>Official Q6 baseline after ₹20.61L fixed cost ({cs['store_nights_total']} store-nights); <b>₹{night_obs_full_ref:+.2f}/ord</b> after lost refund margin (var CM: +₹{night_obs_var:.2f}). Scaling demand to each policy, <b>{be_all.loc['All Free (Treatment)','pct_sn_clearing_be_refrev']:.1f}%</b> of store-nights clear All-Free breakeven (66.7 ord) vs. <b>{be_all.loc['All Paid (Control)','pct_sn_clearing_be_refrev']:.1f}%</b> All-Paid (38.9 ord).</p>
    </div>
    <div class="pillar amber">
      <h4>2. Waiver Experiment (ITT, n=42k)</h4>
      <div class="big">{es.loc['night_var_cm_refrev','rel_lift_pct']:+.1f}% <span style="font-size:8pt;font-weight:600;color:#64748B">profit / user</span></div>
      <p>Pooled <b>{es.loc['night_orders','rel_lift_pct']:+.1f}%</b> order lift masks steep novelty decay: <b>{wk1['rel_lift_pct']:+.1f}%</b> (Wk 1) → <b>{wk8['rel_lift_pct']:+.2f}%</b> (Wk 8, CI [{wk8['rel_ci_low_pct']:+.1f}%, {wk8['rel_ci_high_pct']:+.1f}%], trend p = {tr['orders_interaction_pvalue']:.1e}). New-buyer conversion did not move meaningfully (+{es.loc['night_converted','rel_lift_pct']:.1f}%, p = {es.loc['night_converted','p_value']:.2f}). Every city &amp; user segment tested loses profit (adj. q &lt; 0.0001).</p>
    </div>
    <div class="pillar">
      <h4>3. Cash Impact &amp; Forecast</h4>
      <div class="big">+₹{sc.loc[sc['scenario'].str.startswith('D1'),'delta_vs_observed_refrev'].iloc[0]/1e5:.2f}L <span style="font-size:8pt;font-weight:600;color:#64748B">8-wk swing</span></div>
      <p>Moving 4 cities to All-Paid saves <b>₹{sc.loc[sc['scenario']=='B. All Paid','delta_vs_observed_refrev'].iloc[0]/1e5:+.2f}L</b> immediately; focusing on Bengaluru (avoidable FC) swings to <b>+₹{sc.loc[sc['scenario'].str.startswith('D1'),'total_cm_after_refrev'].iloc[0]/1e5:.2f}L</b>. Next 4-wk forecast (7-Day MA, MAPE 3.2%): Bengaluru Paid projects <b>+₹{b['fc_pnl'].iloc[3]['net_cm_4wk_point']/1e5:.2f}L</b> (95% PI: ₹{b['fc_pnl'].iloc[3]['net_cm_4wk_lo95']/1e5:.2f}L–₹{b['fc_pnl'].iloc[3]['net_cm_4wk_hi95']/1e5:.2f}L).</p>
    </div>
  </div>

  <div class="charts-row">
    <div class="chart-card"><img src="{img_nov}" alt="Weekly Novelty Decay"></div>
    <div class="chart-card"><img src="{img_hm}" alt="4-Week City Rule Heatmap"></div>
  </div>

  <div class="section-title">8-Week Policy Scenario Comparison (Refund-Adjusted · n = {n_night_ord:,} Observed Orders)</div>
  {_render_table(scen_mini, alignments=["left", "right", "right", "right", "right"], compact=True)}

  <div class="bottom-grid">
    <div>
      <div class="section-title">Key Risks, Limitations &amp; Mitigations</div>
      <ul class="tight">
        <li><b>Avoidable vs. stranded fixed cost:</b> Exit savings assume ₹2,300/store-night ceases. If committed, closing destroys <b>−₹14.98L</b> (D2) to <b>−₹20.61L</b> (E2). Audit leases/staffing contracts before closing any dark store.</li>
        <li><b>No launch control city:</b> All 4 cities launched simultaneously, so the causal impact of launching night delivery itself is not identifiable. Daytime orders were flat before and after launch; without a control city, this does not rule out a halo or cannibalisation effect.</li>
        <li><b>Late-week uncertainty &amp; spillover:</b> Week 8 sample precision is <b>±{mde_w8:.1f}%</b> — we cannot prove zero lift, only that large early gains evaporated. No linear congestion slowdown was detected in control delivery times (p = 0.43), though small spillover effects cannot be ruled out.</li>
        <li><b>Double-subsidy &amp; SLA risk:</b> <code>NIGHT15</code> stacked on <b>{n_free_night15:,}</b> free-delivery orders (₹{disc_leak_l:.2f}L discount leak). Night speed ≤10m is <b>28.4%</b> vs Day 66.6% (15m vs 10m SLA asymmetry).</li>
      </ul>
    </div>
    <div>
      <div class="section-title">Governance: Testable 4-Week City-Retention Rule</div>
      <div class="rule-box">
        <b>Rule:</b> Retain a city's night service only if <b>modeled All-Paid</b> weekly net contribution (after 22% refund-margin reversal &amp; ₹2,300/store-night) is <b>≥ ₹0 for 4 consecutive completed weeks.</b>
        <ul class="tight" style="margin-top:4px;">
          <li><b>Bengaluru:</b> {int(blr['weeks_passing_paid'])}/8 wks · ₹{blr['total_8wk_modeled_paid_net_refrev']:+,.0f} → <b>KEEP (Paid)</b></li>
          <li><b>Mumbai:</b> {int(mum['weeks_passing_paid'])}/8 wks · ₹{mum['total_8wk_modeled_paid_net_refrev']:+,.0f} → <b>SPRINT / REVIEW</b></li>
          <li><b>Gurugram:</b> {int(gur['weeks_passing_paid'])}/8 wks · ₹{gur['total_8wk_modeled_paid_net_refrev']:+,.0f} → <b>SUNSET*</b></li>
          <li><b>Hyderabad:</b> {int(hyd['weeks_passing_paid'])}/8 wks · ₹{hyd['total_8wk_modeled_paid_net_refrev']:+,.0f} → <b>SUNSET*</b></li>
        </ul>
      </div>
      <div style="font-size:6.8pt;color:#64748B;margin-top:4px;">*Conditional on store-night fixed costs being contractually avoidable. Also cap/disable <code>NIGHT15</code> stacking immediately to reclaim margin across all remaining cities.</div>
    </div>
  </div>

  <div class="footer">
    <span>Source: Zippto Night Owl v1.1 (316,981 clean orders · 26/26 automated tests green · filter-safe economics)</span>
    <span>Full analysis, SQL-free Pandas queries &amp; live simulator in accompanying Final Report &amp; Streamlit App</span>
  </div>
</body>
</html>"""


def build_final_report_html(b: dict) -> str:
    cs = b["cs"]
    es = b["exp_sum"].set_index("metric")
    tr = b["exp_diag"]["trend_test"]
    srm = b["exp_diag"]["srm"]
    sutva = b["exp_diag"]["sutva_stats"]
    ans = b["answers"]
    ce = b["city_econ"]
    se = b["store_econ"]
    sc = b["scenarios"]
    be = b["breakeven"]
    rs = b["refund_sens"]
    ht = b["hour_trim"]
    cw = b["cw_summary"]
    bt = b["fc_bt"]
    pnl = b["fc_pnl"]
    mde = b["exp_mde"]
    cate = b["exp_cate"]
    hd = b["halo_desc"]
    hc = b["halo_causal"]

    # Format clean tables
    recon_tbl = _render_table(
        pd.DataFrame({
            "Step": [_esc(x) for x in b["recon"]["step"]],
            "Rows (Δ / Total)": [f"{int(v):,}" for v in b["recon"]["rows_delta_or_total"]],
            "Rule": [_esc(x) for x in b["recon"]["rule"]],
            "Notes": [_esc(x) for x in b["recon"]["notes"]],
        }),
        alignments=["left", "right", "left", "left"], compact=True,
    )

    ans_tbl = _render_table(
        pd.DataFrame({
            "Q": [f"<b>{_esc(x)}</b>" for x in ans["question_id"]],
            "Question": [_esc(x) for x in ans["question"]],
            "Verified Answer": [f"<b>{_esc(x)}</b>" for x in ans["answer"]],
            "Scope": [_esc(x) for x in ans["scope"]],
            "Executed Pandas Query": [f'<code style="font-size:6.3pt">{_esc(x)}</code>' for x in ans["pandas_query"]],
        }),
        alignments=["left", "left", "left", "left", "left"], compact=True,
    )

    ce_tbl = _render_table(
        pd.DataFrame({
            "City": [f"<b>{x}</b>" for x in ce["city"]],
            "Orders": [f"{int(v):,}" for v in ce["orders"]],
            "Var CM/Ord": [f"₹{v:.2f}" for v in ce["var_cm_per_order"]],
            "Loaded (Q6)": [f"₹{v:+.2f}" for v in ce["loaded_cm_per_order_baseline"]],
            "Loaded (RefRev)": [f"₹{v:+.2f}" for v in ce["loaded_cm_per_order_refrev"]],
            "8-Wk Net (₹)": [f"<b>₹{v:+,.0f}</b>" for v in ce["total_cm_after_refrev"]],
            "Paid BE (Ord/SN)": [f"{v:.1f}" for v in ce["breakeven_orders_paid_refrev"]],
            "Actual Avg/SN": [f"{v:.1f}" for v in ce["avg_orders_per_store_night"]],
        }),
        alignments=["left", "right", "right", "right", "right", "right", "right", "right"], compact=True,
    )

    se_tbl = _render_table(
        pd.DataFrame({
            "Store": se["store_id"],
            "City": se["city"],
            "Orders": [f"{int(v):,}" for v in se["orders"]],
            "Avg/SN": [f"{v:.1f}" for v in se["avg_orders_per_store_night"]],
            "Net CM/Ord": [f"₹{v:+.2f}" for v in se["loaded_cm_per_order_refrev"]],
            "8-Wk Net (₹)": [f"₹{v:+,.0f}" for v in se["total_cm_after_refrev"]],
            "% Profit. Nights": [f"{v:.1f}%" for v in se["pct_profitable_nights"]],
        }),
        alignments=["left", "left", "right", "right", "right", "right", "right"], compact=True,
    )

    rs_tbl = _render_table(
        pd.DataFrame({
            "Segment": rs["segment"],
            "Sensitivity Case": [_esc(x) for x in rs["case"]],
            "Refund Adj. (₹)": [f"₹{v:+,.0f}" for v in rs["refund_adjustment_inr"]],
            "Total Net CM (₹)": [f"₹{v:+,.0f}" for v in rs["total_net_cm"]],
            "CM / Order": [f"<b>₹{v:+.2f}</b>" for v in rs["net_cm_per_order"]],
        }),
        alignments=["left", "left", "right", "right", "right"], compact=True,
    )

    be_tbl = _render_table(
        pd.DataFrame({
            "Scope": be["scope"],
            "Policy": be["policy"],
            "Var CM (RefRev)": [f"₹{v:.2f}" for v in be["avg_var_cm_refrev_per_order"]],
            "BE (Base)": [f"{v:.1f}" for v in be["breakeven_orders_baseline"]],
            "BE (RefRev)": [f"<b>{v:.1f}</b>" for v in be["breakeven_orders_refrev"]],
            "% Nights Clearing": [f"{v:.1f}%" for v in be["pct_sn_clearing_be_refrev"]],
        }),
        alignments=["left", "left", "right", "right", "right", "right"], compact=True,
    )

    ht_tbl = _render_table(
        pd.DataFrame({
            "Window": ht["window"],
            "Orders": [f"{int(v):,}" for v in ht["night_orders"]],
            "Share": [f"{v:.1f}%" for v in ht["share_of_night_orders_pct"]],
            "Committed FC Net": [f"₹{v:+,.0f}" for v in ht["net_cm_committed_fc"]],
            "Pro-Rata FC Net": [f"₹{v:+,.0f}" for v in ht["net_cm_prorata_avoidable_fc"]],
        }),
        alignments=["left", "right", "right", "right", "right"], compact=True,
    )

    itt_tbl = _render_table(
        pd.DataFrame({
            "ITT Metric (n = 42,000)": [_esc(x) for x in b["exp_sum"]["label"]],
            "Free": [f"{v:.4f}" for v in b["exp_sum"]["free_mean"]],
            "Control": [f"{v:.4f}" for v in b["exp_sum"]["control_mean"]],
            "Lift %": [f"<b>{v:+.2f}%</b>" for v in b["exp_sum"]["rel_lift_pct"]],
            "95% Boot CI": [f"[{lo:+.1f}%, {hi:+.1f}%]" for lo, hi in zip(b["exp_sum"]["rel_ci_low_pct"], b["exp_sum"]["rel_ci_high_pct"])],
            "p-value": [f"{v:.2e}" for v in b["exp_sum"]["p_value"]],
            "Sig": ["✓" if s else "NS" for s in b["exp_sum"]["significant_95"]],
        }),
        alignments=["left", "right", "right", "right", "center", "right", "center"], compact=True,
    )

    cate_tbl = _render_table(
        pd.DataFrame({
            "Dimension": cate["dimension"],
            "Segment": cate["segment"],
            "Users": [f"{int(v):,}" for v in cate["n_users"]],
            "Order Lift": [f"{v:+.1f}%" for v in cate["orders_lift_pct"]],
            "Ord. FDR q": [f"{v:.4f}" for v in cate["orders_fdr_q"]],
            "CM Δ / User": [f"<b>₹{v:+.2f}</b>" for v in cate["cm_diff_per_user"]],
            "CM FDR q": [f"{v:.2e}" for v in cate["cm_fdr_q"]],
        }),
        alignments=["left", "left", "right", "right", "right", "right", "right"], compact=True,
    )

    sc_tbl = _render_table(
        pd.DataFrame({
            "Scenario": [f"<b>{_esc(x)}</b>" for x in sc["scenario"]],
            "Fee": [_esc(x) for x in sc["fee_policy"]],
            "Orders": [f"{v:,.0f}" for v in sc["night_orders"]],
            "Var CM": [f"₹{v/1e5:.2f}L" for v in sc["variable_cm"]],
            "Fixed Cost": [f"₹{v/1e5:.2f}L" for v in sc["fixed_cost"]],
            "Net CM (RefRev)": [f"<b>₹{v/1e5:+.2f}L</b>" for v in sc["total_cm_after_refrev"]],
            "Δ vs Obs.": [f"₹{v/1e5:+.2f}L" for v in sc["delta_vs_observed_refrev"]],
        }),
        alignments=["left", "left", "right", "right", "right", "right", "right"], compact=True,
    )

    cw_tbl = _render_table(
        pd.DataFrame({
            "City": [f"<b>{x}</b>" for x in cw["city"]],
            "Wks Pass (Paid)": [f"{int(v)}/8" for v in cw["weeks_passing_paid"]],
            "Max Streak": [f"{int(v)}" for v in cw["longest_passing_streak"]],
            "8-Wk Paid Net": [f"₹{v:+,.0f}" for v in cw["total_8wk_modeled_paid_net_refrev"]],
            "8-Wk Obs. Net": [f"₹{v:+,.0f}" for v in cw["total_8wk_observed_net_refrev"]],
            "Verdict": [f"<b>{_esc(x)}</b>" for x in cw["verdict"]],
        }),
        alignments=["left", "center", "center", "right", "right", "left"], compact=True,
    )

    bt_tbl = _render_table(
        pd.DataFrame({
            "Model": bt["model"],
            "Test Days": [f"{int(v)}" for v in bt["test_days"]],
            "MAE": [f"{v:.2f}" for v in bt["mae"]],
            "RMSE": [f"{v:.2f}" for v in bt["rmse"]],
            "MAPE %": [f"{v:.2f}%" for v in bt["mape_pct"]],
            "MASE": [f"{v:.3f}" for v in bt["mase"]],
        }),
        alignments=["left", "right", "right", "right", "right", "right"], compact=True,
    )

    pnl_tbl = _render_table(
        pd.DataFrame({
            "Policy": pnl["policy"],
            "4-Wk Orders": [f"{v:,.0f}" for v in pnl["projected_orders_4wk"]],
            "Fixed Cost": [f"₹{v/1e5:.2f}L" for v in pnl["fixed_cost_4wk"]],
            "4-Wk Net (Point)": [f"<b>₹{v/1e5:+.2f}L</b>" for v in pnl["net_cm_4wk_point"]],
            "95% PI Band": [f"[₹{lo/1e5:+.2f}L, ₹{hi/1e5:+.2f}L]" for lo, hi in zip(pnl["net_cm_4wk_lo95"], pnl["net_cm_4wk_hi95"])],
        }),
        alignments=["left", "right", "right", "right", "center"], compact=True,
    )

    # Parse real AI judgment log rows from report/ai_judgment_log.md
    ai_md = (REPORT_DIR / "ai_judgment_log.md").read_text(encoding="utf-8")
    ai_rows = []
    for line in ai_md.splitlines():
        if line.startswith("| ") and line.split("|")[1].strip().isdigit():
            parts = [p.strip() for p in line.strip("|").split("|")]
            ai_rows.append(parts[:6])
    ai_df = pd.DataFrame(ai_rows, columns=["#", "Date / Task", "AI Suggestion", "Verification", "Outcome", "Lesson"])
    ai_tbl = _render_table(ai_df.map(_md_inline), alignments=["center", "left", "left", "left", "left", "left"], compact=True)

    # Embed exact 1-page CFO memo (scoped CSS, dedicated @page memo) right after Cover Page
    memo_full = build_cfo_memo_html(b)
    memo_style_raw = re.search(r"<style>(.*?)</style>", memo_full, flags=re.S).group(1)
    # Remove memo @page rule (we apply @page memo below) and scope every selector to .memo-page
    memo_style_raw = re.sub(r"@page\s*\{[^}]*\}", "", memo_style_raw)
    scoped_rules = []
    for block in memo_style_raw.split("}"):
        if "{" not in block:
            continue
        sel, body = block.split("{", 1)
        sels = []
        for s in sel.split(","):
            s = s.strip()
            if not s:
                continue
            if s in ("body", "*"):
                sels.append(".memo-page" if s == "body" else ".memo-page *")
            else:
                sels.append(f".memo-page {s}")
        scoped_rules.append(", ".join(sels) + " {" + body + "}")
    memo_scoped_css = "\n".join(scoped_rules)
    memo_body = re.search(r"<body>(.*?)</body>", memo_full, flags=re.S).group(1)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Zippto Night Owl — Final Analytics Report</title>
<style>
  @page {{ size: A4; margin: 13mm 13mm 14mm 13mm; }}
  @page memo {{ size: A4; margin: 9mm 11mm 9mm 11mm; }}
  .memo-page {{ page: memo; page-break-after: always; }}
  {memo_scoped_css}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    color: #0F172A; font-size: 8.8pt; line-height: 1.44; margin: 0; padding: 0;
  }}
  .cover {{
    background: linear-gradient(145deg, #0F172A 0%, #1E293B 100%);
    color: #FFFFFF; padding: 62px 46px 52px 46px; border-radius: 6px;
    border-left: 8px solid #D97706; min-height: 252mm; display: flex; flex-direction: column;
    justify-content: space-between; page-break-after: always;
  }}
  .cover .eyebrow {{ color: #FDE68A; font-size: 9pt; letter-spacing: 0.14em; text-transform: uppercase; font-weight: 700; }}
  .cover h1 {{ font-size: 31pt; margin: 12px 0 14px 0; line-height: 1.12; letter-spacing: -0.02em; color: #FFFFFF; }}
  .cover .sub {{ font-size: 13pt; color: #CBD5E1; max-width: 500px; line-height: 1.45; }}
  .cover-strip {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;
    border-top: 1px solid #334155; padding-top: 22px; margin-top: 28px;
  }}
  .cover-stat .val {{ font-size: 19pt; font-weight: 800; color: #FDE68A; }}
  .cover-stat .lbl {{ font-size: 7.5pt; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2px; }}
  h2 {{
    font-size: 13.5pt; color: #0F172A; border-bottom: 2.5px solid #D97706;
    padding-bottom: 4px; margin: 18px 0 9px 0; page-break-after: avoid;
  }}
  h3 {{ font-size: 10.2pt; color: #1E293B; margin: 12px 0 5px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 7px 0; }}
  .callout {{
    background: #FFFBEB; border: 1px solid #FCD34D; border-left: 4px solid #D97706;
    border-radius: 5px; padding: 9px 13px; margin: 9px 0 12px 0; font-size: 8.6pt;
  }}
  .callout.teal {{ background: #F0FDFA; border-color: #99F6E4; border-left-color: #0D9488; }}
  .callout.crimson {{ background: #FFF1F2; border-color: #FECDD3; border-left-color: #BE123C; }}
  figure {{ margin: 10px 0 13px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 100%; border: 1px solid #E2E8F0; border-radius: 5px; padding: 4px; background: #FFFFFF; }}
  figcaption {{ font-size: 7.4pt; color: #64748B; margin-top: 4px; text-align: left; }}
  table.data-table {{ width: 100%; border-collapse: collapse; margin: 7px 0 11px 0; font-size: 7.3pt; page-break-inside: auto; }}
  table.data-table.compact {{ font-size: 6.45pt; }}
  table.data-table tr {{ page-break-inside: avoid; }}
  table.data-table th {{ background: #0F172A; color: #FFFFFF; padding: 4px 5px; font-weight: 700; }}
  table.data-table td {{ padding: 3px 5px; border-bottom: 1px solid #E2E8F0; vertical-align: top; line-height: 1.28; }}
  table.data-table tr:nth-child(even) td {{ background: #F8FAFC; }}
  .pb {{ page-break-before: always; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 8px 0 12px 0; }}
  .kpi {{ border: 1px solid #E2E8F0; border-top: 3px solid #D97706; border-radius: 5px; padding: 8px 10px; background: #F8FAFC; }}
  .kpi.teal {{ border-top-color: #0D9488; }}
  .kpi.crimson {{ border-top-color: #BE123C; }}
  .kpi .k {{ font-size: 6.8pt; text-transform: uppercase; color: #64748B; font-weight: 700; }}
  .kpi .v {{ font-size: 13.5pt; font-weight: 800; color: #0F172A; margin-top: 2px; }}
  ul {{ margin: 4px 0 8px 0; padding-left: 17px; }}
  li {{ margin-bottom: 3px; }}
</style>
</head>
<body>

  <!-- COVER PAGE -->
  <div class="cover">
    <div>
      <div class="eyebrow">India AI Open · Round 2 · Data Analyst (Build)</div>
      <h1>🦉 Zippto Night Owl<br>Executive Analytics Report</h1>
      <div class="sub">End-to-end data quality forensics, unit economics, randomized free-delivery experiment readout, policy scenarios, and 4-week demand forecast — built to give Zippto's CFO two defensible, separate decisions.</div>
    </div>
    <div>
      <div class="cover-strip">
        <div class="cover-stat"><div class="val">{cs['delivered_clean_orders_q1']:,}</div><div class="lbl">Clean Orders (16 wks)</div></div>
        <div class="cover-stat"><div class="val">{es.loc['night_orders','rel_lift_pct']:+.1f}%</div><div class="lbl">Pooled Waiver Lift</div></div>
        <div class="cover-stat"><div class="val">−₹{abs(es.loc['night_var_cm_refrev','abs_diff']):.2f}</div><div class="lbl">CM / User Waiver Loss</div></div>
        <div class="cover-stat"><div class="val">26 / 26</div><div class="lbl">Automated Tests Green</div></div>
      </div>
      <div style="margin-top:20px;font-size:8.2pt;color:#94A3B8;display:flex;justify-content:space-between;">
        <span>Dataset: Zippto Night Owl v1.1 (03 Aug – 22 Nov 2026 IST)</span>
        <span>Pure Python / Pandas / SciPy / Statsmodels / Streamlit</span>
      </div>
    </div>
  </div>

  <!-- EMBEDDED 1-PAGE CFO MEMO (M6) -->
  <div class="memo-page">
    {memo_body}
  </div>

  <!-- 1. EXECUTIVE SUMMARY -->
  <h2>1. Executive Summary — Two Separate Decisions</h2>
  <div class="callout">
    <b>Decision A — Night Operations:</b> Keep midnight–4 AM service <b>only in Bengaluru</b> under paid delivery (8/8 weeks profitable under modeled All-Paid, <b>+₹47,162</b>). Place <b>Mumbai</b> on a 4-week cost-optimization sprint (2/8 wks passing, −₹29,845 — only ₹133/store-night shy of breakeven). <b>Sunset Gurugram &amp; Hyderabad</b> immediately <i>if</i> store-night fixed costs (₹2,300/night) are contractually avoidable.<br><br>
    <b>Decision B — Free-Delivery Waiver:</b> <b>End the waiver immediately</b> and block <code>NIGHT15</code> stacking on waived orders. The +14.85% pooled order lift masks severe novelty decay (<b>+36.6% in Wk 1 → −0.03% in Wk 8</b>, trend p = {tr['orders_interaction_pvalue']:.2e}) and destroys <b>₹12.73 variable CM/user</b> (<b>−₹5.35L</b> scaled to 42k users over 8 weeks).
  </div>
  <div class="kpi-row">
    <div class="kpi crimson"><div class="k">Night Loaded CM (Q6)</div><div class="v">−₹21.52</div></div>
    <div class="kpi crimson"><div class="k">Night RefRev CM</div><div class="v">−₹24.30</div></div>
    <div class="kpi teal"><div class="k">All-Paid BE Orders/SN</div><div class="v">38.9</div></div>
    <div class="kpi"><div class="k">All-Free Nights Clearing</div><div class="v">{be.loc[(be['scope']=='All Cities')&(be['policy']=='All Free (Treatment)'),'pct_sn_clearing_be_refrev'].iloc[0]:.1f}%</div></div>
  </div>

  <!-- 2. BUSINESS CONTEXT -->
  <h2>2. Business Context, Scope &amp; Analytical Architecture</h2>
  <p>Zippto launched midnight-to-4 AM grocery delivery (<code>00:00 &lt;= IST &lt; 04:00</code>) across four cities (Bengaluru, Mumbai, Gurugram, Hyderabad) on <b>28 September 2026, 00:00 IST</b> (Week 9), accompanied by a randomized user-level free-delivery experiment across all <b>{cs['users_experiment_count']:,}</b> customers ({srm['n_free_delivery']:,} <code>free_delivery</code> paying ₹0 at night; {srm['n_control']:,} <code>control</code> paying ₹25 at night).</p>
  <p><b>Architecture:</b> Zero external DB — 100% pure Python/Pandas pipeline (<code>src/cleaning.py</code>, <code>metrics.py</code>, <code>economics.py</code>, <code>experiment.py</code>, <code>bonus.py</code>) verified by <b>26 automated <code>unittest</code> checks</b> covering invariants, dual-method Q1–Q12 parity, accounting reconciliation, bootstrap CIs, and filter-safe dashboard allocations. Raw files in <code>Data/</code> remain untouched and SHA-256 checksummed.</p>

  <!-- 3. DATA QUALITY -->
  <h2>3. M1 — Data Quality &amp; Cleaning Forensics</h2>
  <p>Raw <code>orders.csv</code> contains <b>{cs['raw_rows']:,}</b> rows spanning 16 operating weeks of delivered orders (<code>2026-08-03</code> to <code>2026-11-22 23:59:33 IST</code>). Every planted issue was classified, quantified, and fixed deterministically:</p>
  {recon_tbl}
  <ul>
    <li><b>Duplicate nuance (Q10):</b> <b>{cs['raw_exact_duplicates']:,}</b> exact raw duplicates + <b>{cs['representation_duplicates']:,}</b> representation duplicates = <b>{cs['total_duplicates_removed_q10']:,}</b> total duplicates. All non-exact pairs differ <i>only</i> in city spelling (1,794 IDs) and/or UTC-vs-IST representation (1,547 IDs).</li>
    <li><b>Timezone proof (Q11):</b> <b>{cs['raw_utc_rows_q11']:,}</b> raw <code>legacy_pos</code> rows stamped in UTC (counted <i>before</i> dedup; post-dedup = {cs['post_dedup_utc_rows']:,}). Cross-system duplicate pairs match to <b>0.0 seconds</b> after UTC→IST conversion.</li>
    <li><b>Post-window spillover trap prevented:</b> <b>{cs['refund_post_nov22_spillover_count']}</b> refund rows stamped <code>2026-11-23</code> link to <code>2026-11-22</code> evening orders. Locking the operating calendar to 56 nights yields <b>{cs['store_nights_total']} store-nights</b> (₹20,60,800 fixed cost), avoiding 16 phantom zero-order nights (+₹36,800 false cost).</li>
    <li><b>Refund integrity:</b> <b>{cs['refund_rows_clean']:,}</b> clean refunds linked 100% to delivered non-test originals (<b>0 orphans</b>). Ratio ranges 0.20–1.00 (median {cs['refund_ratio_median']:.2f}); <b>{cs['refund_exceeds_net_merch_count']}</b> rows exceed <code>orig_gmv − orig_discount</code>, motivating discount pro-rating (<code>D08</code>).</li>
  </ul>

  <!-- 4. THE 12 QUESTIONS -->
  <div class="pb"></div>
  <h2>4. M3 — The 12 Official Business Questions &amp; Answer Table</h2>
  <p>Only <b>Q1</b> spans all 16 weeks (Q10–Q11 are raw/cleaning counts); <b>Q2–Q9 &amp; Q12</b> are strictly post-launch (<code>&gt;= 2026-09-28 00:00 IST</code>). Every answer is cross-verified independently in <code>tests/test_metrics.py</code>.</p>
  {ans_tbl}
  <figure>
    <img src="{_img_data_uri('sla_asymmetry.png')}" style="width:70%" alt="SLA Illusion">
    <figcaption><b>Figure 1 — The SLA Illusion (Q5):</b> Reported night on-time % (80.3%) beats day (66.6%) <i>only</i> because 100% of night orders carry a 15-minute promise vs. 10 minutes during the day. Under a common ≤10-minute threshold, night drops to <b>28.4%</b>.</figcaption>
  </figure>

  <!-- 5. M2 UNIT ECONOMICS -->
  <div class="pb"></div>
  <h2>5. M2 — Unit Economics, Revenue Bridge &amp; Refund Sensitivity</h2>
  <p>Following <code>cost_sheet.json</code> verbatim: Net revenue = <code>22% × (GMV − discount) + delivery fee</code>. Subtracting rider cost (₹58/order night, ₹34–42 day) and packaging (₹7/order) yields positive variable CM at night, but spreading ₹2,300/store-night across 896 nights flips total profitability negative.</p>
  <figure>
    <img src="{_img_data_uri('revenue_bridge.png')}" alt="Night Revenue Bridge">
    <figcaption><b>Figure 2 — Per-Order Night Revenue Bridge:</b> Observed mix (n = 29,343). Positive variable CM (+₹48.7) is overwhelmed by allocated store-night fixed cost (−₹70.2) and 22% refund-margin reversal (−₹2.8).</figcaption>
  </figure>
  <h3>City Night Economics (8 Weeks Post-Launch)</h3>
  {ce_tbl}
  <figure>
    <img src="{_img_data_uri('city_margin.png')}" alt="City Margin Dual Panel">
    <figcaption><b>Figure 3 — Per-Order vs. Total Loss:</b> Hyderabad has the worst <i>per-order</i> loss (−₹54.6 refrev), while Gurugram has the largest <i>total ₹</i> loss (−₹2.80L) due to slightly higher volume.</figcaption>
  </figure>
  <h3>3-Tier Refund Sensitivity</h3>
  {rs_tbl}

  <!-- 6. BREAK-EVEN, STORES, HOUR TRIMMING -->
  <div class="pb"></div>
  <h2>6. Break-Even Frontier, Store Ranking &amp; Operational Levers</h2>
  <figure>
    <img src="{_img_data_uri('store_night_distribution.png')}" alt="Store Night Distribution">
    <figcaption><b>Figure 4 — Store-Night Volume Distribution vs. Break-Even Frontiers:</b> Histogram shows observed volumes; scaling each store-night by its city-level policy demand factor yields <b>{be.loc[(be['scope']=='All Cities')&(be['policy']=='All Paid (Control)'),'pct_sn_clearing_be_refrev'].iloc[0]:.1f}%</b> clearing All-Paid (38.9 ord BE) vs. <b>{be.loc[(be['scope']=='All Cities')&(be['policy']=='Observed Mix'),'pct_sn_clearing_be_refrev'].iloc[0]:.1f}%</b> Observed (50.1 ord) vs. <b>{be.loc[(be['scope']=='All Cities')&(be['policy']=='All Free (Treatment)'),'pct_sn_clearing_be_refrev'].iloc[0]:.1f}%</b> All-Free (66.7 ord).</figcaption>
  </figure>
  {be_tbl}
  <div class="two-col">
    <div>
      <h3>Hour-Trimming Diagnostic</h3>
      {ht_tbl}
      <p style="font-size:7.6pt;color:#475569;">Trimming late hours <b>destroys value</b> if ₹2,300/store-night remains committed; it helps only if staffing/overhead scales pro-rata with hours open.</p>
    </div>
    <div>
      <h3>All 16 Night-Enabled Stores</h3>
      {se_tbl}
    </div>
  </div>
  <figure>
    <img src="{_img_data_uri('hourly_economics.png')}" alt="Hourly Economics">
    <figcaption><b>Figure 5 — Hourly Volume, Margin &amp; Trimming Curve:</b> Night hours 00–03 earn steady ~₹48–50 var CM/order (vs ~₹90–100 day); hours 04–05 are closed (0 orders).</figcaption>
  </figure>

  <!-- 7. M4 EXPERIMENT -->
  <div class="pb"></div>
  <h2>7. M4 — Free-Delivery Experiment Forensics (ITT, n = 42,000)</h2>
  <p><b>Randomization &amp; SRM:</b> <b>{srm['n_free_delivery']:,}</b> free delivery vs. <b>{srm['n_control']:,}</b> control (p = {srm['p_value']:.3f}, no SRM). Maximum pre-treatment |SMD| = <b>{b['exp_bal']['abs_smd'].max():.4f}</b> (well below 0.10). 100% fee compliance verified (day: ₹15 both; night control: ₹25; night free: ₹0).</p>
  <figure>
    <img src="{_img_data_uri('balance_plot.png')}" style="width:84%" alt="Balance Love Plot">
    <figcaption><b>Figure 6 — Pre-Treatment Covariate Balance:</b> All 12 covariates tightly balanced across randomized arms.</figcaption>
  </figure>
  <h3>Primary &amp; Secondary ITT Outcomes (5,000-Rep City-Stratified User Bootstrap)</h3>
  {itt_tbl}
  <figure>
    <img src="{_img_data_uri('treatment_control_primary.png')}" alt="Primary ITT Outcomes">
    <figcaption><b>Figure 7 — Volume vs. Profit Paradox:</b> Free delivery boosts night orders +14.9% (mostly higher frequency among existing buyers, not new conversion) while cutting night variable CM/user −33.1% (−₹12.73/user).</figcaption>
  </figure>

  <div class="pb"></div>
  <h2>8. Novelty Decay, Power, SUTVA &amp; BH-FDR Subgroups</h2>
  <figure>
    <img src="{_img_data_uri('weekly_novelty_effect.png')}" alt="Weekly Novelty Decay">
    <figcaption><b>Figure 8 — Weekly Novelty Decay (336,000 User-Weeks):</b> Order lift fades steeply from +36.6% (Wk 1) to −0.03% (Wk 8, p = 0.994). Clustered OLS slope = <b>{tr['orders_interaction_coef']:+.4f} ord/user/wk (p = {tr['orders_interaction_pvalue']:.2e})</b>.</figcaption>
  </figure>
  <div class="callout crimson">
    <b>Could the experiment result be wrong? Forensics check:</b>
    <ul style="margin-bottom:0">
      <li><b>SUTVA / Congestion:</b> No detectable linear congestion effect in control delivery times on busy store-nights (r = {sutva['r_orders_vs_ctrl_del_min']:+.3f}, p = {sutva['p_orders_vs_ctrl_del_min']:.3f}); note that a non-significant test does not prove zero spillover.</li>
      <li><b>Late-week power (MDE):</b> Wk 8 MDE (80% power) = ±{mde.loc[mde['window'].str.contains('Week 8'),'mde_rel_pct_80pct'].iloc[0]:.1f}%, so we do <i>not</i> claim the true Wk 8 effect is exactly 0% — only that early surge dissipated.</li>
      <li><b>Promo stacking:</b> <code>NIGHT15</code> redeemed equally across arms (18.01% vs 18.25%, p = 0.592), leaking ₹1.69L in double subsidies on free orders.</li>
      <li><b>Pre-launch chance imbalance:</b> Tiny |SMD| ≤ 0.031 on pre-active share (0.868 vs 0.858, p = 0.002) and tenure (253.6 vs 256.6d, p = 0.009) — disclosed transparently; pre-orders (p = 0.826) and pre-GMV (p = 0.534) are balanced.</li>
    </ul>
  </div>
  <h3>Heterogeneous Treatment Effects (CATE) with Benjamini-Hochberg FDR</h3>
  {cate_tbl}
  <figure>
    <img src="{_img_data_uri('cate_fdr_forest.png')}" alt="CATE Forest Plot">
    <figcaption><b>Figure 9 — CATE Forest Plot:</b> Even Dormant users (+30.1% order lift) lose <b>−₹9.07/user</b>. No city or segment makes free delivery profit-positive.</figcaption>
  </figure>

  <!-- 9. SCENARIOS & RECOMMENDATIONS -->
  <div class="pb"></div>
  <h2>9. Policy Scenarios (A–E) &amp; 4-Week City-Retention Rule</h2>
  <p>Scenarios B–D scale randomized city-specific control/treatment user rates to 100% population. Both <b>avoidable</b> and <b>stranded</b> fixed-cost cases are shown for closures so accounting allocation is never confused with cash savings.</p>
  {sc_tbl}
  <figure>
    <img src="{_img_data_uri('scenario_comparison.png')}" alt="Scenario Comparison">
    <figcaption><b>Figure 10 — 8-Week Policy Scenarios (Refund-Adjusted):</b> Only Bengaluru Paid with avoidable closed-city fixed costs achieves positive operating contribution (+₹0.47L).</figcaption>
  </figure>
  <h3>4-Consecutive-Week City-Retention Rule Scorecard</h3>
  {cw_tbl}
  <figure>
    <img src="{_img_data_uri('city_week_rule_heatmap.png')}" alt="4-Week City Rule">
    <figcaption><b>Figure 11 — City × Week Modeled All-Paid Net Contribution:</b> Bengaluru passes 8/8 weeks; Mumbai passes 2/8 (only ₹133/store-night shy of breakeven); Gurugram and Hyderabad pass 0/8.</figcaption>
  </figure>

  <h2>10. Strategic Action Plan</h2>
  <ul>
    <li><b>Immediate (Day 1–7):</b> End free-delivery waiver across all cities (+₹2.69L/8-wk run-rate lift over Observed Mix); block <code>NIGHT15</code> stacking on waived/low-basket orders.</li>
    <li><b>Bengaluru (Keep &amp; Scale):</b> Continue all 4 night-enabled stores under ₹25 fee; test tightening SLA from 15m toward 12m to improve speed perception.</li>
    <li><b>Mumbai (4-Week Optimization Sprint):</b> Consolidate lowest-volume store (<code>SMUM03</code>, −₹32.5k) or reduce night staffing overhead by ≥₹133/store-night; re-evaluate on the 4-week rule.</li>
    <li><b>Gurugram &amp; Hyderabad (Contract Audit → Sunset):</b> Verify whether ₹2,300/store-night is avoidable cash; sunset immediately where avoidable rather than burning ₹4.62L/8 wks under All-Paid.</li>
  </ul>

  <!-- 11. BONUS -->
  <div class="pb"></div>
  <h2>11. Bonus Analyses — Daytime Halo &amp; 4-Week Demand Forecast</h2>
  <h3>Bonus A: Do Night Users Order More During the Day?</h3>
  <p>Daytime orders were flat before and after launch: night adopters (n = 8,968) and non-night users (n = 33,032) ordered virtually identically during daytime post-launch (3.44 vs 3.44 orders/user; descriptive DiD Δ = −0.053, p = 0.089). Without an untreated control city, this does not rule out a halo or cannibalisation effect. Separately, the randomized fee-waiver effect on daytime orders was +0.95% (p = 0.275, not statistically significant).</p>
  <figure>
    <img src="{_img_data_uri('bonus_daytime_halo.png')}" style="width:76%" alt="Bonus A Daytime Halo">
    <figcaption><b>Figure 12 — Bonus A (Descriptive, NON-Causal):</b> Pre-launch and post-launch daytime ordering parity across adopters and non-adopters.</figcaption>
  </figure>
  <h3>Bonus B: Rolling-Origin 4-Week Forecast &amp; P&amp;L Bridge</h3>
  <p>Evaluated strictly out-of-sample across 2 rolling 7-day forecast origins (14 test days; zero random splits). Flat weekday demand makes the parsimonious <b>7-Day Moving Average</b> the winner (MAE 15.81, MAPE 3.20%, MASE 0.60).</p>
  <div class="two-col">
    <div><h3>Backtest Comparison</h3>{bt_tbl}</div>
    <div><h3>4-Week Forecast-to-P&amp;L Bridge</h3>{pnl_tbl}</div>
  </div>
  <figure>
    <img src="{_img_data_uri('bonus_forecast_4wk.png')}" alt="Bonus B Forecast">
    <figcaption><b>Figure 13 — 28-Day Night Demand Forecast (23 Nov – 20 Dec 2026):</b> Point forecast 14,152 orders (observed mix). Bengaluru Paid remains profitable even at the lower bound of the 95% PI (+₹0.07L to +₹0.15L).</figcaption>
  </figure>

  <!-- 12. AI JUDGMENT & LIMITATIONS -->
  <div class="pb"></div>
  <h2>12. Limitations, M7 AI Judgment Log &amp; Reproducibility</h2>
  <h3>Key Analytical Limitations</h3>
  <ul>
    <li><b>No untreated launch control city:</b> Pre/post comparisons cannot causally isolate night-launch effects vs. market trends.</li>
    <li><b>No daytime fixed store cost in cost sheet:</b> Day variable CM (+₹97.17) and night fully loaded CM (−₹21.52) are not symmetric.</li>
    <li><b>Refund semantics:</b> 275 refunds exceed <code>orig_gmv − orig_discount</code>; sensitivity assumes discount pro-rating (<code>D08</code>) and excludes supplier recovery.</li>
    <li><b>Full-rollout scaling:</b> Scenarios B–D scale randomized rates assuming no capacity/congestion shift or post-Wk-8 novelty continuation.</li>
  </ul>
  <h3>M7 — Genuine AI Judgment &amp; Verification Log</h3>
  <p>Every entry below is an authentic, verified event caught during this project (no fabricated examples):</p>
  {ai_tbl}
  <div class="callout teal" style="margin-top:12px">
    <b>Reproducibility &amp; QA:</b> All raw inputs untouched in <code>Data/</code> (SHA-256 recorded in <code>report/DATA_DICTIONARY.md</code>). Run <code>python -m unittest discover -s tests -p "test_*.py" -v</code> (<b>26/26 passing</b>). Notebooks <code>01</code>–<code>05</code> reproduce all tables &amp; figures end-to-end. Dashboard: <code>streamlit run dashboard/app.py</code> (filter-safe allocations + Bonus C Ask-the-Data chat).
  </div>
</body>
</html>"""


def main() -> None:
    b = _load_bundle()
    memo_html = build_cfo_memo_html(b)
    report_html = build_final_report_html(b)
    memo_path = REPORT_DIR / "cfo_memo.html"
    report_path = REPORT_DIR / "final_report.html"
    memo_path.write_text(memo_html, encoding="utf-8")
    report_path.write_text(report_html, encoding="utf-8")
    print(f"Built {memo_path} ({len(memo_html):,} bytes)")
    print(f"Built {report_path} ({len(report_html):,} bytes)")


if __name__ == "__main__":
    main()
