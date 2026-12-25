"""Publication-grade 'Night Owl' Matplotlib chart builders (220 DPI, editorial style)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch

from src.config import CITY_COLORS, FIGURES_DIR, PALETTE

# Global editorial styling
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#EEF2F7",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "text.color": PALETTE["navy"],
        "axes.labelcolor": PALETTE["slate"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
    }
)


def _save(fig: plt.Figure, filename: str) -> str:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def generate_m2_charts(econ: dict, m3_numeric: dict) -> list[str]:
    """Generate all M2 & M3 editorial figures saved to outputs/figures/."""
    saved = []

    # 1. Revenue Bridge Waterfall (INR per night order, showing Gross GMV->Net CM nicely scaled)
    wf = econ["waterfall"]
    # Focus waterfall from Merch CM (22%) -> Net CM/order so every ₹ bar is crystal clear!
    sub = wf.iloc[3:].copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    labels = sub["step"].tolist()
    vals = sub["inr_per_order"].tolist()
    kinds = sub["kind"].tolist()

    bottoms, heights, colors = [], [], []
    running = 0.0
    for v, k in zip(vals, kinds):
        if k == "subtotal" or k == "total":
            bottoms.append(min(0.0, v))
            heights.append(abs(v))
            running = v
            colors.append(PALETTE["navy"] if k == "subtotal" else (PALETTE["teal"] if v >= 0 else PALETTE["crimson"]))
        else:
            b = running + v if v < 0 else running
            bottoms.append(b)
            heights.append(abs(v))
            running += v
            colors.append(PALETTE["teal"] if v >= 0 else PALETTE["crimson"])

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    ax.axhline(0, color=PALETTE["slate"], linewidth=1.0)
    for i, (b, h, v, k) in enumerate(zip(bottoms, heights, vals, kinds)):
        y_top = b + h if v >= 0 else b
        va = "bottom" if v >= 0 else "top"
        offset = 3.0 if v >= 0 else -3.0
        txt = f"₹{v:,.1f}" if k != "delta" else f"{v:+,.1f}"
        ax.text(i, y_top + offset, txt, ha="center", va=va, fontsize=8.8, fontweight="bold",
                color=PALETTE["navy"] if k != "delta" else (PALETTE["teal"] if v >= 0 else PALETTE["crimson"]))

    # Connector lines
    run_line = 0.0
    for i in range(len(vals) - 1):
        if kinds[i] in ("subtotal", "total"):
            run_line = vals[i]
        else:
            run_line += vals[i]
        ax.plot([i + 0.31, i + 0.69], [run_line, run_line], color="#CBD5E1", linewidth=1.0, linestyle="--")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("₹ per delivered night order")
    ax.set_ylim(-52, 138)
    gmv_val = float(wf.loc[wf["step"] == "Gross GMV", "inr_per_order"].iloc[0])
    merch_val = float(wf.loc[wf["step"] == "Merch CM (22%)", "inr_per_order"].iloc[0])
    var_val = float(wf.loc[wf["step"] == "Variable CM", "inr_per_order"].iloc[0])
    ref_val = float(wf.loc[wf["step"] == "Refund Margin Rev.", "inr_per_order"].iloc[0])
    fc_val = float(wf.loc[wf["step"] == "Fixed Store Cost", "inr_per_order"].iloc[0])
    net_val = float(wf.loc[wf["step"] == "Net CM / Order", "inr_per_order"].iloc[0])
    base_val = m3_numeric["q6_night_full_cm"]
    ax.set_title(
        f"Night Order Unit Economics Waterfall (Post-Launch Observed Mix, n = {int(econ['city_economics']['orders'].sum()):,} orders)\n"
        f"22% Merch CM (₹{merch_val:.1f} on ₹{gmv_val:.1f} AOV) → Variable CM +₹{var_val:.1f} → Fully Loaded Net CM ₹{net_val:+.1f}*",
        fontsize=11.3, fontweight="bold", loc="left", pad=12,
    )
    ax.text(
        0.0, -0.22,
        f"*Includes 22% refund-margin reversal (₹{ref_val:.1f}/order) and allocated store-night fixed cost (₹{fc_val:.1f}/order across 896 nights). "
        f"Official Q6 baseline without refund reversal is ₹{base_val:+.1f}/order.",
        transform=ax.transAxes, fontsize=7.8, color=PALETTE["muted"],
    )
    saved.append(_save(fig, "revenue_bridge.png"))

    # 2. City Margin Dual Panel (Per Order vs Total ₹ Lakhs)
    ce = econ["city_economics"].sort_values("loaded_cm_per_order_refrev", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    y = np.arange(len(ce))
    bar_h = 0.34
    ax1.barh(y + bar_h / 2, ce["var_cm_per_order"], height=bar_h, color=PALETTE["teal"], label="Variable CM / order")
    ax1.barh(y - bar_h / 2, ce["loaded_cm_per_order_refrev"], height=bar_h, color=PALETTE["crimson"], label="Fully Loaded (w/ refund rev.)")
    ax1.axvline(0, color=PALETTE["navy"], linewidth=1.0)
    for i, r in ce.iterrows():
        ax1.text(r["var_cm_per_order"] + 1.5, i + bar_h / 2, f"₹{r['var_cm_per_order']:.1f}", va="center", fontsize=8.3, color=PALETTE["teal"], fontweight="bold")
        lx = r["loaded_cm_per_order_refrev"]
        ax1.text(lx - 1.5 if lx < 0 else lx + 1.5, i - bar_h / 2, f"₹{lx:.1f}",
                 va="center", ha="right" if lx < 0 else "left", fontsize=8.3, color=PALETTE["crimson"] if lx < 0 else PALETTE["teal"], fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ce["city"], fontsize=10, fontweight="bold")
    ax1.set_xlabel("₹ per night order")
    ax1.set_xlim(-78, 72)
    ax1.set_title("Per-Order Contribution Margin", fontsize=10.5, fontweight="bold", loc="left")
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.2,
    )

    tot_lakhs = ce["total_cm_after_refrev"] / 1e5
    tot_colors = [PALETTE["teal"] if v >= 0 else PALETTE["crimson"] for v in tot_lakhs]
    ax2.barh(y, tot_lakhs, height=0.52, color=tot_colors)
    ax2.axvline(0, color=PALETTE["navy"], linewidth=1.0)
    for i, v in enumerate(tot_lakhs):
        ax2.text(v - 0.12 if v < 0 else v + 0.12, i, f"₹{v:+.2f}L",
                 va="center", ha="right" if v < 0 else "left", fontsize=8.8, fontweight="bold",
                 color=PALETTE["crimson"] if v < 0 else PALETTE["teal"])
    ax2.set_xlabel("Total 8-Week Net Night Contribution (₹ Lakhs)")
    ax2.set_xlim(tot_lakhs.min() * 1.38, max(0.8, tot_lakhs.max() * 1.5))
    ax2.set_title("Total 8-Week Net Operating Loss / Profit", fontsize=10.5, fontweight="bold", loc="left")

    fig.suptitle(
        "City Night Economics: All 4 Cities Earn Positive Variable CM; Every City Is Negative in the 50/50 Observed Mix",
        fontsize=11.2, fontweight="bold", y=1.02,
    )
    saved.append(_save(fig, "city_margin.png"))

    # 3. Store-Night Order Distribution vs Break-Even Frontier (896 store-nights)
    sn = econ["store_nights"]
    be = econ["breakeven"]
    be_all = be[be["scope"] == "All Cities"].set_index("policy")["breakeven_orders_refrev"].to_dict()
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    bins = np.arange(0, sn["night_orders"].max() + 5, 3)
    for city in ["Hyderabad", "Gurugram", "Mumbai", "Bengaluru"]:
        vals = sn.loc[sn["city"] == city, "night_orders"]
        ax.hist(vals, bins=bins, alpha=0.55, label=f"{city} (med {vals.median():.0f})", color=CITY_COLORS[city], edgecolor="white", linewidth=0.4)

    for pol, col, ls, y_frac in [
        ("All Paid (Control)", PALETTE["teal"], "-", 0.94),
        ("Observed Mix", PALETTE["navy"], "--", 0.80),
        ("All Free (Treatment)", PALETTE["amber"], ":", 0.66),
    ]:
        x_be = be_all[pol]
        ax.axvline(x_be, color=col, linewidth=2.0, linestyle=ls)
        ax.text(x_be + 0.6, ax.get_ylim()[1] * y_frac, f"{pol.split(' (')[0]}\nBE: {x_be:.1f}",
                color=col, fontsize=8.0, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.95))

    ax.set_xlabel("Delivered Night Orders per Store-Night")
    ax.set_ylabel("Count of Store-Nights (Total = 896)")
    ax.set_xlim(0, 77)
    be_pct = be[be["scope"] == "All Cities"].set_index("policy")["pct_sn_clearing_be_refrev"].to_dict()
    ax.set_title(
        "Observed Store-Night Volumes vs. Policy Break-Even Frontiers (8 Weeks, Refund-Adjusted)\n"
        f"Policy-scaled % clearing BE: All-Paid {be_pct['All Paid (Control)']:.1f}% | Observed {be_pct['Observed Mix']:.1f}% | All-Free {be_pct['All Free (Treatment)']:.1f}%",
        fontsize=10.8, fontweight="bold", loc="left", pad=10,
    )
    ax.legend(title="City", frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.4, loc="upper left")
    saved.append(_save(fig, "store_night_distribution.png"))

    # 4. Hourly Volume & Variable CM Curve + Hour-Trimming Insight
    hr = econ["hourly_economics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.44})
    colors_h = [PALETTE["amber"] if bool(r["is_night"]) else PALETTE["teal"] for _, r in hr.iterrows()]
    ax1.bar(hr["local_hour"], hr["orders"], color=colors_h, width=0.78)
    ax1.axvspan(-0.5, 3.5, color=PALETTE["amber_soft"], alpha=0.25, zorder=0)
    ax1.axvspan(3.5, 5.5, color="#F1F5F9", alpha=0.8, zorder=0)
    ax1.text(4.5, hr["orders"].max() * 0.52, "Closed\n04-06", ha="center", va="center", fontsize=7.5, color=PALETTE["muted"], rotation=90)
    ax1_t = ax1.twinx()
    night_hr = hr[(hr["orders"] > 0) & (hr["local_hour"] <= 3)]
    day_hr = hr[(hr["orders"] > 0) & (hr["local_hour"] >= 6)]
    ax1_t.plot(night_hr["local_hour"], night_hr["var_cm_per_order"], color=PALETTE["navy"], marker="o", markersize=4.5, linewidth=1.9)
    ax1_t.plot(day_hr["local_hour"], day_hr["var_cm_per_order"], color=PALETTE["navy"], marker="o", markersize=4.5, linewidth=1.9)
    ax1_t.set_ylabel("Variable CM / Order (₹)", color=PALETTE["navy"])
    ax1_t.set_ylim(38, 109)
    ax1_t.spines["top"].set_visible(False)
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
    ax1.set_xlabel("IST Hour of Day")
    ax1.set_ylabel("Post-Launch Delivered Orders (8 wks)")
    ax1.set_ylim(0, hr["orders"].max() * 1.15)
    ax1.set_title("Volume & Variable CM by IST Hour", fontsize=10.5, fontweight="bold", loc="left")
    ax1.legend(
        handles=[
            Patch(color=PALETTE["amber"], label="Night (00-04)"),
            Patch(color=PALETTE["teal"], label="Day (06-24)"),
            plt.Line2D([0], [0], color=PALETTE["navy"], marker="o", label="Var CM / order (₹)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
        fontsize=8, frameon=True, facecolor="white", edgecolor=PALETTE["border"],
    )

    ht = econ["hour_trimming"]
    y_t = np.arange(len(ht))
    w_t = 0.35
    ax2.barh(y_t + w_t / 2, ht["net_cm_committed_fc"] / 1e5, height=w_t, color=PALETTE["crimson"], label="FC committed (₹2,300)")
    ax2.barh(y_t - w_t / 2, ht["net_cm_prorata_avoidable_fc"] / 1e5, height=w_t, color=PALETTE["indigo"], label="FC pro-rata w/ hours")
    ax2.axvline(0, color=PALETTE["navy"], linewidth=1.0)
    ax2.set_yticks(y_t)
    ax2.set_yticklabels(["00-04 (4h)", "00-03 (3h)", "00-02 (2h)", "00-01 (1h)"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("8-Week Night Net CM (₹ Lakhs)")
    ax2.set_title("Hour-Trimming Diagnostic", fontsize=10.5, fontweight="bold", loc="left")
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
        fontsize=7.8, frameon=True, facecolor="white", edgecolor=PALETTE["border"],
    )

    fig.suptitle(
        "Operating Hour Economics: Trimming Hours Helps Only If Store-Night Fixed Costs Are Avoidable",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    saved.append(_save(fig, "hourly_economics.png"))

    # 5. Five Policy Scenarios Comparison (₹ Lakhs, refund-adjusted)
    sc = econ["scenarios"].copy()
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    vals_s = sc["total_cm_after_refrev"] / 1e5
    y_s = np.arange(len(sc))
    cols_s = [
        PALETTE["teal"] if v > 0.01 else (PALETTE["muted"] if abs(v) <= 0.01 else (PALETTE["navy"] if "Observed" in n else PALETTE["crimson"]))
        for v, n in zip(vals_s, sc["scenario"])
    ]
    ax.barh(y_s, vals_s, color=cols_s, height=0.62)
    ax.axvline(0, color=PALETTE["navy"], linewidth=1.0)
    for i, v in enumerate(vals_s):
        c_txt = (
            PALETTE["teal"] if v > 0.01
            else (PALETTE["muted"] if abs(v) <= 0.01 else (PALETTE["navy"] if "Observed" in sc.iloc[i]["scenario"] else PALETTE["crimson"]))
        )
        ax.text(v + (0.25 if v >= 0 else -0.25), i, f"₹{v:+.2f}L",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.8, fontweight="bold", color=c_txt)
    ax.set_yticks(y_s)
    ax.set_yticklabels(sc["scenario"], fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("8-Week Total Night Contribution After Refund Margin Reversal (₹ Lakhs)")
    ax.set_xlim(min(vals_s.min() * 1.22, -23), max(vals_s.max() * 1.35, 6))
    ax.set_title(
        "Policy Scenario Comparison (8 Weeks Post-Launch, Refund-Adjusted)\n"
        "Modeled from city-specific randomized control/treatment rates; D2/E2 show stranded fixed-cost stress",
        fontsize=11, fontweight="bold", loc="left", pad=10,
    )
    saved.append(_save(fig, "scenario_comparison.png"))

    # 6. 4-Week City-Retention Rule Heatmap (4 Cities x 8 Weeks, Modeled All-Paid Net ₹ Thousands)
    cw = econ["city_week_rule"]
    piv = cw.pivot(index="city", columns="post_launch_week", values="modeled_paid_net_cm_refrev") / 1e3
    piv = piv.reindex(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    vmax = max(abs(piv.values.min()), abs(piv.values.max()), 1.0)
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"Wk {w}\n(Cal {w+8})" for w in range(1, 9)], fontsize=9)
    ax.set_yticks(range(4))
    ax.set_yticklabels(piv.index, fontsize=10, fontweight="bold")
    for i in range(4):
        for j in range(8):
            val = piv.values[i, j]
            mark = "✓" if val >= 0 else "✗"
            ax.text(j, i, f"{mark}\n₹{val:+.1f}k", ha="center", va="center", fontsize=8.3,
                    fontweight="bold", color=PALETTE["navy"])
    # Highlight latest 4 consecutive completed weeks (Wk 5-8)
    rect = plt.Rectangle((3.5, -0.5), 4.0, 4.0, fill=False, edgecolor=PALETTE["navy"], linewidth=2.5, linestyle="--")
    ax.add_patch(rect)
    ax.text(5.5, -0.68, "Latest 4-week evaluation window", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["navy"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Net CM (₹ Thousands)")
    ax.set_title(
        "4-Consecutive-Week City-Retention Rule (Modeled All-Paid, After Refund Rev. & ₹2,300/Store-Night)",
        fontsize=11, fontweight="bold", loc="left", pad=22,
    )
    ax.grid(False)
    saved.append(_save(fig, "city_week_rule_heatmap.png"))

    # 7. SLA Asymmetry Chart (Q5: Promise Adherence vs <=10 Min Common Speed)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cats = ["Reported On-Time %\n(Night: 15m SLA | Day: 10m SLA)", "Standardized Speed\n(Common <= 10 min Threshold)"]
    night_vals = [m3_numeric["q5_night_ontime_pct"], m3_numeric["q5_night_within10_pct"]]
    day_vals = [m3_numeric["q5_day_ontime_pct"], m3_numeric["q5_day_within10_pct"]]
    xc = np.arange(len(cats))
    w = 0.34
    ax.bar(xc - w / 2, day_vals, width=w, color=PALETTE["teal"], label="Day (06-24 IST, 10m SLA)")
    ax.bar(xc + w / 2, night_vals, width=w, color=PALETTE["amber"], label="Night (00-04 IST, 15m SLA)")
    for i in range(2):
        ax.text(xc[i] - w / 2, day_vals[i] + 1.5, f"{day_vals[i]:.1f}%", ha="center", fontsize=9.8, fontweight="bold", color=PALETTE["teal"])
        ax.text(xc[i] + w / 2, night_vals[i] + 1.5, f"{night_vals[i]:.1f}%", ha="center", fontsize=9.8, fontweight="bold", color=PALETTE["amber"])
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("% of Delivered Orders")
    ax.set_ylim(0, 98)
    ax.set_title(
        "The SLA Illusion (Q5): Night Looks Better Only Because Its Promise Is 5 Minutes Easier",
        fontsize=10.8, fontweight="bold", loc="left", pad=12,
    )
    ax.legend(frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.8)
    saved.append(_save(fig, "sla_asymmetry.png"))

    return saved


def generate_m4_charts(exp: dict) -> list[str]:
    """Generate all 4 M4 editorial experiment forensics figures."""
    saved = []

    # 1. Balance Love Plot (|SMD|)
    bal = exp["balance"].sort_values("abs_smd", ascending=True).reset_index(drop=True)
    srm = exp["srm"]
    fig, ax = plt.subplots(figsize=(9.5, 5.1))
    y = np.arange(len(bal))
    colors = [PALETTE["teal"] if v < 0.05 else (PALETTE["amber"] if v < 0.1 else PALETTE["crimson"]) for v in bal["abs_smd"]]
    ax.hlines(y, 0, bal["abs_smd"], color="#CBD5E1", linewidth=1.6, zorder=1)
    ax.scatter(bal["abs_smd"], y, color=colors, s=68, zorder=2, edgecolor="white", linewidth=0.8)
    ax.axvline(0.05, color=PALETTE["teal"], linestyle="--", linewidth=1.3, label="Tight balance (|SMD| = 0.05)")
    ax.axvline(0.10, color=PALETTE["crimson"], linestyle=":", linewidth=1.4, label="Common diagnostic ref (|SMD| = 0.10)")
    ax.set_yticks(y)
    ax.set_yticklabels(bal["covariate"], fontsize=9)
    ax.set_xlabel("|Standardized Mean Difference| (Free Delivery vs. Control)")
    ax.set_xlim(0, max(0.12, bal["abs_smd"].max() * 1.35))
    ax.set_title(
        f"Pre-Treatment Randomization Balance (n = {srm['n_total']:,} assigned users)\n"
        f"SRM Check: {srm['n_free_delivery']:,} Free vs {srm['n_control']:,} Control (p = {srm['p_value']:.3f}) — Max |SMD| = {bal['abs_smd'].max():.4f}",
        fontsize=11, fontweight="bold", loc="left", pad=10,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.3)
    saved.append(_save(fig, "balance_plot.png"))

    # 2. Primary ITT Outcomes Dual Panel (Orders lift vs Variable CM loss per user!)
    smry = exp["summary"].set_index("metric")
    ord_r = smry.loc["night_orders"]
    conv_r = smry.loc["night_conversion_pct"] if "night_conversion_pct" in smry.index else smry.loc["night_converted"]
    cm_r = smry.loc["night_var_cm_refrev"]
    day_r = smry.loc["day_orders"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"wspace": 0.34})
    # Left panel: relative % lift with 95% stratified bootstrap CI
    metrics_l = [
        ("Night Orders\n(PRIMARY)", ord_r),
        ("Night Conv.\n(≥1 Order)", conv_r),
        ("Day Orders\n(Spillover)", day_r),
        ("Night Var CM*\n/ User (₹)", cm_r),
    ]
    x_l = np.arange(len(metrics_l))
    lifts = [r["rel_lift_pct"] for _, r in metrics_l]
    err_lo = [r["rel_lift_pct"] - r["rel_ci_low_pct"] for _, r in metrics_l]
    err_hi = [r["rel_ci_high_pct"] - r["rel_lift_pct"] for _, r in metrics_l]
    c_bars = [PALETTE["teal"] if (r["rel_ci_low_pct"] > 0) else (PALETTE["crimson"] if r["rel_ci_high_pct"] < 0 else PALETTE["muted"]) for _, r in metrics_l]
    ax1.bar(x_l, lifts, color=c_bars, width=0.58, alpha=0.92)
    ax1.errorbar(x_l, lifts, yerr=[err_lo, err_hi], fmt="none", ecolor=PALETTE["navy"], elinewidth=1.8, capsize=5)
    ax1.axhline(0, color=PALETTE["navy"], linewidth=1.0)
    for i, (lbl, r) in enumerate(metrics_l):
        y_txt = r["rel_ci_high_pct"] + 2.5 if r["rel_lift_pct"] >= 0 else r["rel_ci_low_pct"] - 3.0
        va = "bottom" if r["rel_lift_pct"] >= 0 else "top"
        ax1.text(i, y_txt, f"{r['rel_lift_pct']:+.1f}%\n(p={r['p_value']:.2g})", ha="center", va=va, fontsize=8.0, fontweight="bold", color=c_bars[i])
    ax1.set_xticks(x_l)
    ax1.set_xticklabels([m[0] for m in metrics_l], fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Relative Lift % (Free vs. Control, 95% Boot CI)")
    ax1.set_ylim(min(min(lifts) - 18, -45), max(max(lifts) + 18, 32))
    ax1.set_title("ITT Relative Lift (8-Week Pooled)", fontsize=10.5, fontweight="bold", loc="left")

    # Right panel: Night Variable CM (refund-adjusted) per assigned user — Control vs Free
    vals_cm = [cm_r["control_mean"], cm_r["free_mean"]]
    ax2.bar([0, 1], vals_cm, color=[PALETTE["teal"], PALETTE["amber"]], width=0.52)
    for i, v in enumerate(vals_cm):
        ax2.text(i, v + 0.9, f"₹{v:.2f}", ha="center", fontsize=10, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Control\n(₹25 Night Fee)", "Free Delivery\n(₹0 Night Fee)"], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("₹ Night Variable CM / Assigned User (8 wks)")
    ax2.set_ylim(0, max(vals_cm) * 1.28)
    ax2.set_title(
        f"Profit Impact: ₹{cm_r['abs_diff']:+.2f}/User ({cm_r['rel_lift_pct']:+.1f}%)",
        fontsize=10.5, fontweight="bold", loc="left", color=PALETTE["crimson"],
    )
    ax2.text(
        0.78, 0.90,
        f"Total 8-wk loss if scaled\nto all 42k users:\n₹{cm_r['abs_diff'] * 42000 / 1e5:,.2f} Lakhs",
        transform=ax2.transAxes, ha="center", va="top", fontsize=8.3, fontweight="bold",
        color=PALETTE["crimson"], bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["crimson_soft"], ec=PALETTE["crimson"], alpha=0.55),
    )

    fig.suptitle(
        "Free Delivery Experiment (ITT, n = 42,000 Users): Higher Orders, Substantially Lower Profit per User",
        fontsize=11.3, fontweight="bold", y=1.02,
    )
    saved.append(_save(fig, "treatment_control_primary.png"))

    # 3. Weekly Novelty Effect (THE SHOWSTOPPER!)
    wk = exp["weekly"]
    tr = exp["trend_results"]
    mde_w8 = exp["mde"].loc[exp["mde"]["window"].str.contains("Week 8"), "mde_rel_pct_80pct"].iloc[0]

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    x_w = wk["post_launch_week"].to_numpy()
    y_w = wk["rel_lift_pct"].to_numpy()
    lo_w = wk["rel_ci_low_pct"].to_numpy()
    hi_w = wk["rel_ci_high_pct"].to_numpy()

    ax.fill_between(x_w, lo_w, hi_w, color=PALETTE["amber"], alpha=0.18, label="95% Stratified User-Bootstrap CI")
    ax.plot(x_w, y_w, color=PALETTE["amber"], marker="o", markersize=7.5, linewidth=2.4, label="Weekly % Lift (Night Orders / User)")
    ax.axhline(0, color=PALETTE["navy"], linewidth=1.2, linestyle="--", label="Zero Effect Line (0%)")
    ax.axhline(ord_r["rel_lift_pct"], color=PALETTE["muted"], linewidth=1.1, linestyle=":", label=f"8-Wk Pooled Avg ({ord_r['rel_lift_pct']:+.1f}%)")

    for i in range(len(x_w)):
        va = "bottom" if i % 2 == 0 or y_w[i] > 5 else "top"
        dy = 2.0 if va == "bottom" else -2.2
        ax.text(x_w[i], y_w[i] + dy, f"{y_w[i]:+.1f}%", ha="center", va=va, fontsize=8.4, fontweight="bold", color=PALETTE["navy"])

    ax.set_xticks(x_w)
    ax.set_xticklabels([f"Wk {w}\n(Cal {w+8})" for w in x_w], fontsize=9)
    ax.set_ylabel("Relative % Lift (Free Delivery vs. Control)")
    ax.set_ylim(min(lo_w.min() - 6, -15), hi_w.max() + 9)
    ax.set_title(
        "Weekly Novelty Decay: Free-Delivery Lift Fades Steeply Over 8 Post-Launch Weeks\n"
        f"Clustered Trend Test: slope = {tr['orders_interaction_coef']:+.4f} orders/user/wk (p = {tr['orders_interaction_pvalue']:.2e}) | "
        f"Wk 8 MDE (80% power) = ±{mde_w8:.1f}%",
        fontsize=10.8, fontweight="bold", loc="left", pad=12,
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.3)
    ax.text(
        0.0, -0.17,
        "Note: A point estimate near 0% in late weeks whose 95% CI crosses 0% means the effect is statistically inconclusive — not proven to be exactly zero.",
        transform=ax.transAxes, fontsize=7.8, color=PALETTE["muted"],
    )
    saved.append(_save(fig, "weekly_novelty_effect.png"))

    # 4. CATE Forest Plot (City & Pre-Launch Segment with BH-FDR significance!)
    cate = exp["cate"][exp["cate"]["dimension"].isin(["City", "Pre-Launch Segment"])].copy()
    cate["row_label"] = cate["dimension"].str.replace("Pre-Launch Segment", "Segment") + ": " + cate["segment"]
    cate = cate.iloc[::-1].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True, gridspec_kw={"wspace": 0.14})
    yc = np.arange(len(cate))
    # Left: Orders % lift
    c_ord = [PALETTE["teal"] if bool(r["orders_sig_fdr_05"]) else PALETTE["muted"] for _, r in cate.iterrows()]
    ax1.errorbar(
        cate["orders_lift_pct"], yc,
        xerr=[cate["orders_lift_pct"] - cate["orders_lift_ci_low_pct"], cate["orders_lift_ci_high_pct"] - cate["orders_lift_pct"]],
        fmt="o", color=PALETTE["navy"], ecolor="#94A3B8", elinewidth=1.7, capsize=4, markersize=0, zorder=1,
    )
    ax1.scatter(cate["orders_lift_pct"], yc, color=c_ord, s=75, zorder=2, edgecolor="white")
    ax1.axvline(0, color=PALETTE["navy"], linestyle="--", linewidth=1.0)
    ax1.set_yticks(yc)
    ax1.set_yticklabels(cate["row_label"], fontsize=9.2, fontweight="bold")
    ax1.set_xlabel("Night Orders / User Lift % (95% Boot CI)")
    ax1.set_title("Order Lift by Subgroup (FDR-Colored)", fontsize=10.5, fontweight="bold", loc="left")

    # Right: Incremental Variable CM / User (₹)
    c_cm = [PALETTE["crimson"] if bool(r["cm_sig_fdr_05"]) and r["cm_diff_per_user"] < 0 else (PALETTE["teal"] if bool(r["cm_sig_fdr_05"]) else PALETTE["muted"]) for _, r in cate.iterrows()]
    ax2.errorbar(
        cate["cm_diff_per_user"], yc,
        xerr=[cate["cm_diff_per_user"] - cate["cm_diff_ci_low"], cate["cm_diff_ci_high"] - cate["cm_diff_per_user"]],
        fmt="o", color=PALETTE["navy"], ecolor="#94A3B8", elinewidth=1.7, capsize=4, markersize=0, zorder=1,
    )
    ax2.scatter(cate["cm_diff_per_user"], yc, color=c_cm, s=75, zorder=2, edgecolor="white")
    ax2.axvline(0, color=PALETTE["navy"], linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Incremental Night Var. CM / User (₹, 95% Boot CI)")
    ax2.set_title("Profit Impact / User (FDR-Colored)", fontsize=10.5, fontweight="bold", loc="left")

    fig.suptitle(
        "Heterogeneous Treatment Effects (CATE) with Benjamini-Hochberg FDR Correction (q < 0.05)\n"
        "Testing whether free delivery pays off for ANY city or pre-launch customer segment",
        fontsize=11.1, fontweight="bold", y=1.03,
    )
    saved.append(_save(fig, "cate_fdr_forest.png"))

    return saved


def generate_bonus_charts(bonus: dict) -> list[str]:
    """Generate editorial Bonus A (Daytime Halo) and Bonus B (4-Week Forecast + P&L) figures."""
    saved = []

    # 1. Bonus A: Pre- vs Post-Launch Daytime Orders/User (Exposing Selection Bias!)
    hd = bonus["halo_descriptive"]
    hs = bonus["halo_summary"]
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    x = np.arange(2)
    w = 0.34
    pre_vals = [hd.loc[0, "pre_day_orders_per_user"], hd.loc[1, "pre_day_orders_per_user"]]
    post_vals = [hd.loc[0, "post_day_orders_per_user"], hd.loc[1, "post_day_orders_per_user"]]
    ax.bar(x - w / 2, pre_vals, width=w, color=PALETTE["muted"], label="Pre-Launch (Wks 1–8)")
    ax.bar(x + w / 2, post_vals, width=w, color=PALETTE["teal"], label="Post-Launch (Wks 9–16)")
    for i in range(2):
        ax.text(x[i] - w / 2, pre_vals[i] + 0.08, f"{pre_vals[i]:.2f}", ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["muted"])
        ax.text(x[i] + w / 2, post_vals[i] + 0.08, f"{post_vals[i]:.2f}", ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["teal"])
        d_val = post_vals[i] - pre_vals[i]
        ax.text(x[i], max(pre_vals[i], post_vals[i]) + 0.42, f"Δ = {d_val:+.2f} orders/user", ha="center",
                fontsize=8.6, fontweight="bold", color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec=PALETTE["border"]))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"Night Adopters\n(n = {int(hd.loc[0,'users']):,})",
            f"Non-Night Users\n(n = {int(hd.loc[1,'users']):,})",
        ],
        fontsize=9.8, fontweight="bold",
    )
    ax.set_ylabel("Daytime Orders / User (8-Week Window)")
    ax.set_ylim(0, max(post_vals) * 1.38)
    ax.set_title(
        "Bonus A — Daytime Halo Check: Night Adopters vs. Non-Night Users (Descriptive, NON-Causal)\n"
        f"Pre-launch ratio: {hs['pre_launch_ratio_adopters_vs_non']:.2f}× | Post-launch ratio: {hs['post_launch_ratio_adopters_vs_non']:.2f}× | "
        f"Descriptive DiD Δ = {hs['did_delta_diff_orders']:+.3f} (p = {hs['did_delta_pvalue']:.3f})",
        fontsize=10.6, fontweight="bold", loc="left", pad=12,
    )
    ax.legend(
        frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=8.5,
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
    )
    saved.append(_save(fig, "bonus_daytime_halo.png"))

    # 2. Bonus B: 4-Week Daily Forecast + Backtest MAE Comparison
    fc = bonus["forecast"]
    full = fc["forecast_full"].copy()
    full["date_dt"] = pd.to_datetime(full["date"])
    obs = full[full["kind"] == "Observed"]
    pred = full[full["kind"] == "Forecast"]
    bt = fc["backtest"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.85, 1], "wspace": 0.28})
    ax1.plot(obs["date_dt"], obs["orders"], color=PALETTE["navy"], linewidth=1.9, label="Observed Daily Night Orders")
    ax1.plot(pred["date_dt"], pred["orders"], color=PALETTE["amber"], linewidth=2.2, linestyle="--", label=f"Forecast ({fc['winner']})")
    ax1.fill_between(pred["date_dt"], pred["lo_95"], pred["hi_95"], color=PALETTE["amber"], alpha=0.14, label="95% Prediction Interval")
    ax1.fill_between(pred["date_dt"], pred["lo_80"], pred["hi_80"], color=PALETTE["amber"], alpha=0.26, label="80% Prediction Interval")
    ax1.axvline(obs["date_dt"].max(), color=PALETTE["muted"], linestyle=":", linewidth=1.2)
    ax1.set_ylabel("Daily Delivered Night Orders")
    ax1.set_title(
        f"4-Week Forecast: {fc['total_4wk_point_orders']:,.0f} Total Night Orders (23 Nov – 20 Dec)",
        fontsize=10.5, fontweight="bold", loc="left",
    )
    ax1.tick_params(axis="x", rotation=25)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=PALETTE["border"], fontsize=7.8)

    y_b = np.arange(len(bt))
    b_cols = [PALETTE["teal"] if i == 0 else PALETTE["muted"] for i in range(len(bt))]
    ax2.barh(y_b, bt["mae"], color=b_cols, height=0.55)
    for i, r in bt.iterrows():
        ax2.text(r["mae"] + 1.0, i, f"{r['mae']:.1f}  (MAPE {r['mape_pct']:.1f}%)", va="center", fontsize=8.3,
                 fontweight="bold", color=PALETTE["teal"] if i == 0 else PALETTE["slate"])
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(bt["model"], fontsize=8.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Out-of-Sample MAE (orders/day)")
    ax2.set_xlim(0, bt["mae"].max() * 1.52)
    ax2.set_title("Rolling-Origin Backtest (14 Test Days)", fontsize=10.5, fontweight="bold", loc="left")

    fig.suptitle(
        "Bonus B — 4-Week Night Demand Forecast Selected by Rolling-Origin Out-of-Sample Error",
        fontsize=11.3, fontweight="bold", y=1.02,
    )
    saved.append(_save(fig, "bonus_forecast_4wk.png"))

    return saved

