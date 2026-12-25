"""M2 — Unit Economics, Store-Night Frontier, Refund Sensitivity, Promo Forensics,
Hour-Trimming Diagnostics, 5 Policy Scenarios, and 4-Week City-Retention Rule.

Reuses canonical tables from M1 (`Data/processed/*.parquet`) and cost sheet from `src/config.py`.
Zero hardcoded target numbers — everything reconciles mathematically from source data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    HOUR_BAND_ORDER,
    OUTPUTS_DIR,
    load_cost_sheet,
)
from src.metrics import load_canonical_tables


def _compute_bridge_row(df: pd.DataFrame, fixed_cost: float, store_nights: int) -> dict:
    """Aggregate exact order-level revenue bridge for a slice of delivered orders."""
    n = int(len(df))
    gmv = float(df["gmv"].sum())
    discount = float(df["discount"].sum())
    net_merch = float(df["net_merchandise_value"].sum())
    merch_cm = float(df["merch_contribution"].sum())
    fee = float(df["delivery_fee"].sum())
    rider = float(df["rider_cost"].sum())
    pkg = float(df["packaging_cost"].sum())
    var_cm = float(df["variable_cm"].sum())
    ref_amt = float(df["refund_amount"].sum())
    ref_rev = float(df["refund_margin_reversal"].sum())
    full_base = var_cm - fixed_cost
    full_refrev = var_cm - ref_rev - fixed_cost
    return {
        "orders": n,
        "store_nights": int(store_nights),
        "gmv": gmv,
        "discount": discount,
        "net_merch": net_merch,
        "merch_cm_22pct": merch_cm,
        "delivery_fee": fee,
        "rider_cost": rider,
        "packaging_cost": pkg,
        "variable_cm": var_cm,
        "refund_amount": ref_amt,
        "refund_margin_reversal": ref_rev,
        "fixed_cost": float(fixed_cost),
        "total_cm_baseline": full_base,
        "total_cm_after_refrev": full_refrev,
        "aov": gmv / n if n else np.nan,
        "var_cm_per_order": var_cm / n if n else np.nan,
        "var_cm_after_refrev_per_order": (var_cm - ref_rev) / n if n else np.nan,
        "loaded_cm_per_order_baseline": full_base / n if n else np.nan,
        "loaded_cm_per_order_refrev": full_refrev / n if n else np.nan,
        "refund_rate_pct": ref_amt / gmv * 100.0 if gmv else np.nan,
        "on_time_pct": float(df["on_time"].mean() * 100.0) if n else np.nan,
        "within_10_min_pct": float(df["within_10_min"].mean() * 100.0) if n else np.nan,
    }


def _compute_breakeven_table(
    post_night: pd.DataFrame,
    store_nights: pd.DataFrame,
    users: pd.DataFrame,
    fixed_per_sn: float,
) -> pd.DataFrame:
    """Break-even orders/store-night using POLICY-SCALED store-night volume per fee policy.

    Scales each store-night's observed volume by the policy demand ratio derived from
    the randomized arms:
      paid_factor(city) = (ctrl_orders / ctrl_users) / (obs_orders / total_users)
      free_factor(city) = (free_orders / free_users) / (obs_orders / total_users)
    Also retains `pct_obs_sn_clearing_be_refrev` for comparison against raw observed volume.
    """
    c_pop = users.groupby("city")["customer_id"].nunique()
    c_ctrl = users[users["experiment_group"] == "control"].groupby("city")["customer_id"].nunique()
    c_free = users[users["experiment_group"] == "free_delivery"].groupby("city")["customer_id"].nunique()
    c_obs = post_night.groupby("city").size()
    c_ctrl_o = post_night[post_night["experiment_group"] == "control"].groupby("city").size()
    c_free_o = post_night[post_night["experiment_group"] == "free_delivery"].groupby("city").size()

    paid_fac_city = ((c_ctrl_o / c_ctrl) / (c_obs / c_pop)).to_dict()
    free_fac_city = ((c_free_o / c_free) / (c_obs / c_pop)).to_dict()

    sn_scaled = store_nights.copy()
    sn_scaled["obs_orders"] = sn_scaled["night_orders"].astype(float)
    sn_scaled["paid_scaled_orders"] = sn_scaled.apply(
        lambda r: r["obs_orders"] * paid_fac_city[r["city"]], axis=1
    )
    sn_scaled["free_scaled_orders"] = sn_scaled.apply(
        lambda r: r["obs_orders"] * free_fac_city[r["city"]], axis=1
    )

    rows = []
    scopes = [("All Cities", post_night, sn_scaled)] + [
        (c, post_night[post_night["city"] == c], sn_scaled[sn_scaled["city"] == c])
        for c in sorted(store_nights["city"].unique())
    ]
    policies = [
        ("Observed Mix", lambda d: d, "obs_orders"),
        ("All Paid (Control)", lambda d: d[d["experiment_group"] == "control"], "paid_scaled_orders"),
        ("All Free (Treatment)", lambda d: d[d["experiment_group"] == "free_delivery"], "free_scaled_orders"),
    ]
    for scope_name, ord_sub, sn_sub in scopes:
        actual = sn_sub["obs_orders"]
        for policy_name, fn, vol_col in policies:
            p_df = fn(ord_sub)
            scaled_vol = sn_sub[vol_col]
            vcm = float(p_df["variable_cm"].sum() / len(p_df))
            vcm_ref = float(p_df["variable_cm_after_refund_rev"].sum() / len(p_df))
            be_base = fixed_per_sn / vcm if vcm > 0 else np.inf
            be_ref = fixed_per_sn / vcm_ref if vcm_ref > 0 else np.inf
            rows.append(
                {
                    "scope": scope_name,
                    "policy": policy_name,
                    "sample_orders": int(len(p_df)),
                    "avg_var_cm_per_order": vcm,
                    "avg_var_cm_refrev_per_order": vcm_ref,
                    "breakeven_orders_baseline": be_base,
                    "breakeven_orders_refrev": be_ref,
                    "actual_sn_mean_orders": float(actual.mean()),
                    "policy_scaled_sn_mean_orders": float(scaled_vol.mean()),
                    "actual_sn_median_orders": float(actual.median()),
                    "policy_scaled_sn_median_orders": float(scaled_vol.median()),
                    "actual_sn_p25_orders": float(actual.quantile(0.25)),
                    "actual_sn_p75_orders": float(actual.quantile(0.75)),
                    "actual_sn_min_orders": int(actual.min()),
                    "actual_sn_max_orders": int(actual.max()),
                    "store_nights_count": int(len(sn_sub)),
                    "pct_sn_clearing_be_baseline": float((scaled_vol >= be_base).mean() * 100.0)
                    if np.isfinite(be_base)
                    else 0.0,
                    "pct_sn_clearing_be_refrev": float((scaled_vol >= be_ref).mean() * 100.0)
                    if np.isfinite(be_ref)
                    else 0.0,
                    "pct_obs_sn_clearing_be_refrev": float((actual >= be_ref).mean() * 100.0)
                    if np.isfinite(be_ref)
                    else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _compute_scenarios(
    post_night: pd.DataFrame,
    store_nights: pd.DataFrame,
    users: pd.DataFrame,
    fixed_per_sn: float,
) -> tuple[pd.DataFrame, list[str]]:
    """Model the 5 required policy scenarios using city-specific randomized per-user rates."""
    city_pop = users.groupby("city")["customer_id"].nunique().to_dict()
    city_arm_pop = (
        users.groupby(["city", "experiment_group"])["customer_id"].nunique().to_dict()
    )
    city_sn = store_nights.groupby("city")["store_night_id"].count().to_dict()

    # Exact city x arm per-assigned-user economics
    arm_metrics = {}
    for city in sorted(city_pop.keys()):
        for arm in ("control", "free_delivery"):
            sub = post_night[(post_night["city"] == city) & (post_night["experiment_group"] == arm)]
            n_users = city_arm_pop[(city, arm)]
            scale = city_pop[city] / n_users
            arm_metrics[(city, arm)] = {
                "orders": len(sub) * scale,
                "gmv": sub["gmv"].sum() * scale,
                "discount": sub["discount"].sum() * scale,
                "net_merch": sub["net_merchandise_value"].sum() * scale,
                "merch_cm_22pct": sub["merch_contribution"].sum() * scale,
                "delivery_fee": sub["delivery_fee"].sum() * scale,
                "rider_cost": sub["rider_cost"].sum() * scale,
                "packaging_cost": sub["packaging_cost"].sum() * scale,
                "variable_cm": sub["variable_cm"].sum() * scale,
                "refund_amount": sub["refund_amount"].sum() * scale,
                "refund_margin_reversal": sub["refund_margin_reversal"].sum() * scale,
                "store_nights": city_sn[city],
                "fixed_cost": city_sn[city] * fixed_per_sn,
            }

    # Dynamically identify cities with positive modeled All-Paid net contribution (refrev-adjusted)
    all_paid_city_net = {
        c: arm_metrics[(c, "control")]["variable_cm"]
        - arm_metrics[(c, "control")]["refund_margin_reversal"]
        - arm_metrics[(c, "control")]["fixed_cost"]
        for c in sorted(city_pop.keys())
    }
    strong_cities = [c for c, val in all_paid_city_net.items() if val > 0]
    if not strong_cities:
        # Fallback to top 2 cities (Bengaluru & Mumbai check) if none exceed 0
        strong_cities = [
            c for c, _ in sorted(all_paid_city_net.items(), key=lambda x: x[1], reverse=True)[:2]
        ]

    # Scenario A: Observed mix (actual)
    obs = _compute_bridge_row(post_night, store_nights["fixed_cost"].sum(), len(store_nights))
    obs_net_refrev = obs["total_cm_after_refrev"]

    def _sum_cities(cities: list[str], arm: str, total_fixed_override: float | None = None,
                    sn_override: int | None = None) -> dict:
        keys = [
            "orders", "gmv", "discount", "net_merch", "merch_cm_22pct", "delivery_fee",
            "rider_cost", "packaging_cost", "variable_cm", "refund_amount",
            "refund_margin_reversal", "store_nights", "fixed_cost",
        ]
        agg = {k: sum(arm_metrics[(c, arm)][k] for c in cities) for k in keys}
        if total_fixed_override is not None:
            agg["fixed_cost"] = total_fixed_override
        if sn_override is not None:
            agg["store_nights"] = sn_override
        agg["total_cm_baseline"] = agg["variable_cm"] - agg["fixed_cost"]
        agg["total_cm_after_refrev"] = agg["variable_cm"] - agg["refund_margin_reversal"] - agg["fixed_cost"]
        agg["cm_per_order_after_refrev"] = (
            agg["total_cm_after_refrev"] / agg["orders"] if agg["orders"] > 0 else np.nan
        )
        return agg

    total_fixed_all = float(store_nights["fixed_cost"].sum())
    total_sn_all = int(len(store_nights))

    specs = [
        (
            "A. Observed Mix",
            "All 4 cities",
            "~50/50 free/paid",
            "Actual observed",
            "All 896 nights committed",
            obs,
            "Baseline realized performance (8 post-launch weeks).",
        ),
        (
            "B. All Paid",
            "All 4 cities",
            "₹25 fee (100%)",
            "Modeled (control arm scaled)",
            "All 896 nights committed",
            _sum_cities(list(sorted(city_pop.keys())), "control"),
            "Assumes control user rate scales to 100% population without congestion shift.",
        ),
        (
            "C. All Free",
            "All 4 cities",
            "₹0 fee (100%)",
            "Modeled (treatment arm scaled)",
            "All 896 nights committed",
            _sum_cities(list(sorted(city_pop.keys())), "free_delivery"),
            "Assumes +lift persists at 100% scale; ignores possible novelty decay & congestion.",
        ),
        (
            f"D1. {' + '.join(strong_cities)} Only (Paid, Avoidable FC)",
            ", ".join(strong_cities),
            "₹25 fee (100%)",
            "Modeled (control arm scaled)",
            "Closed-city FC avoided",
            _sum_cities(strong_cities, "control"),
            "Best-case closure assumption: closed-city store-night ₹2,300 is 100% avoidable cash.",
        ),
        (
            f"D2. {' + '.join(strong_cities)} Only (Paid, Stranded FC)",
            ", ".join(strong_cities),
            "₹25 fee (100%)",
            "Modeled (control arm scaled)",
            "Closed-city FC stranded",
            _sum_cities(strong_cities, "control", total_fixed_override=total_fixed_all, sn_override=total_sn_all),
            "Conservative stress: lease/staffing ₹2,300 remains committed during exit.",
        ),
        (
            "E1. No Nights (Avoidable FC)",
            "None (closed)",
            "No service",
            "Zero night activity",
            "All FC avoided",
            {
                "orders": 0.0, "gmv": 0.0, "discount": 0.0, "net_merch": 0.0,
                "merch_cm_22pct": 0.0, "delivery_fee": 0.0, "rider_cost": 0.0,
                "packaging_cost": 0.0, "variable_cm": 0.0, "refund_amount": 0.0,
                "refund_margin_reversal": 0.0, "store_nights": 0, "fixed_cost": 0.0,
                "total_cm_baseline": 0.0, "total_cm_after_refrev": 0.0,
                "cm_per_order_after_refrev": np.nan,
            },
            "Assumes zero daytime migration and 100% avoidable fixed store-night cost.",
        ),
        (
            "E2. No Nights (Stranded FC)",
            "None (closed)",
            "No service",
            "Zero night activity",
            "All FC stranded",
            {
                "orders": 0.0, "gmv": 0.0, "discount": 0.0, "net_merch": 0.0,
                "merch_cm_22pct": 0.0, "delivery_fee": 0.0, "rider_cost": 0.0,
                "packaging_cost": 0.0, "variable_cm": 0.0, "refund_amount": 0.0,
                "refund_margin_reversal": 0.0, "store_nights": total_sn_all,
                "fixed_cost": total_fixed_all, "total_cm_baseline": -total_fixed_all,
                "total_cm_after_refrev": -total_fixed_all, "cm_per_order_after_refrev": np.nan,
            },
            "Worst-case exit if all night fixed costs are locked in short-term contracts.",
        ),
    ]

    scen_rows = []
    for name, cities_open, fee_pol, basis, fc_note, agg, assumption in specs:
        cm_per_ord = (
            agg["total_cm_after_refrev"] / agg["orders"] if agg["orders"] > 0 else np.nan
        )
        scen_rows.append(
            {
                "scenario": name,
                "cities_open": cities_open,
                "fee_policy": fee_pol,
                "demand_basis": basis,
                "fixed_cost_assumption": fc_note,
                "night_orders": float(agg["orders"]),
                "gmv": float(agg["gmv"]),
                "discount": float(agg["discount"]),
                "net_merch": float(agg["net_merch"]),
                "merch_cm_22pct": float(agg["merch_cm_22pct"]),
                "delivery_fee": float(agg["delivery_fee"]),
                "rider_cost": float(agg["rider_cost"]),
                "packaging_cost": float(agg["packaging_cost"]),
                "variable_cm": float(agg["variable_cm"]),
                "refund_margin_reversal": float(agg["refund_margin_reversal"]),
                "store_nights": int(agg["store_nights"]),
                "fixed_cost": float(agg["fixed_cost"]),
                "total_cm_baseline": float(agg["total_cm_baseline"]),
                "total_cm_after_refrev": float(agg["total_cm_after_refrev"]),
                "cm_per_order_after_refrev": cm_per_ord,
                "delta_vs_observed_refrev": float(agg["total_cm_after_refrev"] - obs_net_refrev),
                "key_assumption": assumption,
            }
        )
    return pd.DataFrame(scen_rows), strong_cities


def _compute_city_week_rule(
    post_night: pd.DataFrame,
    store_nights: pd.DataFrame,
    users: pd.DataFrame,
    fixed_per_sn: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate 4-consecutive-completed-week city-retention rule (modeled All-Paid)."""
    city_pop = users.groupby("city")["customer_id"].nunique().to_dict()
    city_ctrl_pop = (
        users[users["experiment_group"] == "control"]
        .groupby("city")["customer_id"]
        .nunique()
        .to_dict()
    )

    rows = []
    for city in sorted(city_pop.keys()):
        scale = city_pop[city] / city_ctrl_pop[city]
        for pl_wk in range(1, 9):
            sn_sub = store_nights[
                (store_nights["city"] == city) & (store_nights["post_launch_week"] == pl_wk)
            ]
            n_sn = int(len(sn_sub))
            fc = n_sn * fixed_per_sn

            obs_sub = post_night[
                (post_night["city"] == city) & (post_night["post_launch_week"] == pl_wk)
            ]
            obs_net_refrev = float(
                obs_sub["variable_cm"].sum() - obs_sub["refund_margin_reversal"].sum() - fc
            )

            ctrl_sub = obs_sub[obs_sub["experiment_group"] == "control"]
            paid_orders_est = float(len(ctrl_sub) * scale)
            paid_var_cm_est = float(ctrl_sub["variable_cm"].sum() * scale)
            paid_refrev_est = float(ctrl_sub["refund_margin_reversal"].sum() * scale)
            paid_net_refrev = paid_var_cm_est - paid_refrev_est - fc

            rows.append(
                {
                    "city": city,
                    "post_launch_week": pl_wk,
                    "calendar_week": pl_wk + 8,
                    "store_nights": n_sn,
                    "fixed_cost": fc,
                    "observed_orders": int(len(obs_sub)),
                    "observed_net_cm_refrev": obs_net_refrev,
                    "modeled_paid_orders": paid_orders_est,
                    "modeled_paid_var_cm": paid_var_cm_est,
                    "modeled_paid_refrev": paid_refrev_est,
                    "modeled_paid_net_cm_refrev": paid_net_refrev,
                    "passes_week": bool(paid_net_refrev >= 0.0),
                }
            )
    detail_df = pd.DataFrame(rows)

    summary_rows = []
    for city in sorted(city_pop.keys()):
        sub = detail_df[detail_df["city"] == city].sort_values("post_launch_week")
        flags = sub["passes_week"].tolist()
        max_streak = cur = 0
        for f in flags:
            cur = cur + 1 if f else 0
            max_streak = max(max_streak, cur)
        last_4_pass = bool(all(flags[-4:]))
        summary_rows.append(
            {
                "city": city,
                "weeks_evaluated": len(flags),
                "weeks_passing_paid": int(sum(flags)),
                "longest_passing_streak": int(max_streak),
                "passes_latest_4_consecutive": last_4_pass,
                "passes_ever_4_consecutive": bool(max_streak >= 4),
                "total_8wk_modeled_paid_net_refrev": float(sub["modeled_paid_net_cm_refrev"].sum()),
                "total_8wk_observed_net_refrev": float(sub["observed_net_cm_refrev"].sum()),
                "verdict": "KEEP (Paid)" if last_4_pass else "RESTRUCTURE / SUNSET",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return detail_df, summary_df


def run_economics_analysis(write_outputs: bool = True) -> dict:
    """Execute complete M2 unit economics & scenario suite."""
    tables = load_canonical_tables()
    orders = tables["orders"]
    users = tables["users"]
    store_nights = tables["store_nights"]
    cost_sheet = load_cost_sheet()
    fixed_per_sn = cost_sheet["night_store_cost_per_store_per_night_inr"]

    post = orders.loc[orders["is_post_launch"]].copy()
    post_night = post.loc[post["is_night"]].copy()
    post_day = post.loc[~post["is_night"]].copy()

    # 1. City Economics (night + day reference)
    city_rows = []
    for city in sorted(post["city"].unique()):
        cn = post_night[post_night["city"] == city]
        csn = store_nights[store_nights["city"] == city]
        ctrl_n = cn[cn["experiment_group"] == "control"]
        row = {"city": city}
        row.update(_compute_bridge_row(cn, csn["fixed_cost"].sum(), len(csn)))
        row["paid_var_cm_per_order"] = float(ctrl_n["variable_cm"].sum() / len(ctrl_n))
        row["paid_var_cm_refrev_per_order"] = float(
            ctrl_n["variable_cm_after_refund_rev"].sum() / len(ctrl_n)
        )
        row["breakeven_orders_paid_refrev"] = (
            fixed_per_sn / row["paid_var_cm_refrev_per_order"]
            if row["paid_var_cm_refrev_per_order"] > 0
            else np.inf
        )
        row["avg_orders_per_store_night"] = float(csn["night_orders"].mean())
        row["day_orders_ref"] = int(len(post_day[post_day["city"] == city]))
        row["day_var_cm_per_order_ref"] = float(
            post_day.loc[post_day["city"] == city, "variable_cm"].mean()
        )
        city_rows.append(row)
    city_econ = (
        pd.DataFrame(city_rows)
        .sort_values("loaded_cm_per_order_baseline", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Store Economics (16 night-enabled stores + Pareto ranking)
    store_rows = []
    for sid in sorted(store_nights["store_id"].unique()):
        sn_sub = store_nights[store_nights["store_id"] == sid]
        ord_sub = post_night[post_night["store_id"] == sid]
        row = {"store_id": sid, "city": str(sn_sub["city"].iloc[0])}
        row.update(_compute_bridge_row(ord_sub, sn_sub["fixed_cost"].sum(), len(sn_sub)))
        row["avg_orders_per_store_night"] = float(sn_sub["night_orders"].mean())
        row["profitable_store_nights"] = int(
            (sn_sub["night_fully_loaded_cm_after_refund_rev"] >= 0).sum()
        )
        row["pct_profitable_nights"] = float(
            row["profitable_store_nights"] / len(sn_sub) * 100.0
        )
        store_rows.append(row)
    store_econ = (
        pd.DataFrame(store_rows)
        .sort_values("total_cm_after_refrev", ascending=False)
        .reset_index(drop=True)
    )
    store_econ["cum_net_cm_after_refrev"] = store_econ["total_cm_after_refrev"].cumsum()

    # 3. Hour-band economics (post-launch)
    hb_rows = []
    for hb in HOUR_BAND_ORDER:
        sub = post[post["hour_band"] == hb]
        is_n = hb == "Night (00-04)"
        fc = float(store_nights["fixed_cost"].sum()) if is_n else 0.0
        sn_cnt = int(len(store_nights)) if is_n else 0
        row = {"hour_band": hb, "is_night_band": is_n}
        row.update(_compute_bridge_row(sub, fc, sn_cnt))
        row["allocated_fixed_cost_note"] = (
            "Full ₹2,060,800 night store fixed cost" if is_n else "No day fixed store cost in cost sheet"
        )
        hb_rows.append(row)
    hour_band_econ = pd.DataFrame(hb_rows)

    # 4. Hourly economics (0-23 IST, flagging inactive 04-05)
    hr_rows = []
    for h in range(24):
        sub = post[post["local_hour"] == h]
        alloc_fc = float(sub["allocated_fixed_cost"].sum()) if len(sub) else 0.0
        row = {"local_hour": h, "hour_label": f"{h:02d}:00", "is_night": h in (0, 1, 2, 3)}
        row.update(_compute_bridge_row(sub, alloc_fc, 0))
        row["note"] = (
            "Inactive (0 orders)"
            if len(sub) == 0
            else ("Order-attributed fixed-cost allocation (NOT hourly cash)" if h in (0, 1, 2, 3) else "Day variable CM only")
        )
        hr_rows.append(row)
    hourly_econ = pd.DataFrame(hr_rows)

    # 5. Hour-Trimming Diagnostic (00-04 vs 00-03 vs 00-02 vs 00-01)
    trim_rows = []
    total_fc_night = float(store_nights["fixed_cost"].sum())
    for label, hrs in [
        ("Keep 00:00-04:00 (4 hrs, current)", [0, 1, 2, 3]),
        ("Trim to 00:00-03:00 (3 hrs)", [0, 1, 2]),
        ("Trim to 00:00-02:00 (2 hrs)", [0, 1]),
        ("Trim to 00:00-01:00 (1 hr)", [0]),
    ]:
        sub = post_night[post_night["local_hour"].isin(hrs)]
        var_after_ref = float(sub["variable_cm_after_refund_rev"].sum())
        fc_committed = total_fc_night
        fc_prorata = total_fc_night * (len(hrs) / 4.0)
        trim_rows.append(
            {
                "window": label,
                "hours_open": len(hrs),
                "night_orders": int(len(sub)),
                "share_of_night_orders_pct": float(len(sub) / len(post_night) * 100.0),
                "var_cm_after_refrev": var_after_ref,
                "var_cm_per_order_refrev": var_after_ref / len(sub),
                "net_cm_committed_fc": var_after_ref - fc_committed,
                "net_cm_prorata_avoidable_fc": var_after_ref - fc_prorata,
                "delta_vs_current_committed": (var_after_ref - fc_committed)
                - (float(post_night["variable_cm_after_refund_rev"].sum()) - fc_committed),
                "delta_vs_current_prorata": (var_after_ref - fc_prorata)
                - (float(post_night["variable_cm_after_refund_rev"].sum()) - fc_committed),
            }
        )
    hour_trimming = pd.DataFrame(trim_rows)

    # 6. Refund Sensitivity (3 transparent cases)
    ref_sens_rows = []
    for seg_name, sub, fc in [
        ("Night (00-04 IST)", post_night, total_fc_night),
        ("Day (06-24 IST)", post_day, 0.0),
    ]:
        n = len(sub)
        var_cm = float(sub["variable_cm"].sum())
        ref_amt = float(sub["refund_amount"].sum())
        ref_rev = float(sub["refund_margin_reversal"].sum())
        ref_sens_rows.extend(
            [
                {
                    "segment": seg_name,
                    "case": "1. Baseline (cost_sheet.json verbatim)",
                    "refund_adjustment_inr": 0.0,
                    "total_variable_cm": var_cm,
                    "fixed_cost": fc,
                    "total_net_cm": var_cm - fc,
                    "net_cm_per_order": (var_cm - fc) / n,
                    "note": "Official Q6 formula; ignores lost margin on refunded items.",
                },
                {
                    "segment": seg_name,
                    "case": "2. Economic Recommended (22% refund-margin reversal)",
                    "refund_adjustment_inr": -ref_rev,
                    "total_variable_cm": var_cm - ref_rev,
                    "fixed_cost": fc,
                    "total_net_cm": var_cm - ref_rev - fc,
                    "net_cm_per_order": (var_cm - ref_rev - fc) / n,
                    "note": "Pro-rates discount (D08); reverses 22% margin earned on refunded goods.",
                },
                {
                    "segment": seg_name,
                    "case": "3. Severe Stress (100% refunded GMV cash loss)",
                    "refund_adjustment_inr": -ref_amt,
                    "total_variable_cm": var_cm - ref_amt,
                    "fixed_cost": fc,
                    "total_net_cm": var_cm - ref_amt - fc,
                    "net_cm_per_order": (var_cm - ref_amt - fc) / n,
                    "note": "Worst-case stress only (assumes zero supplier recovery/insurance).",
                },
            ]
        )
    refund_sens = pd.DataFrame(ref_sens_rows)

    # 7. Break-even table (policy-scaled store-night volumes!)
    breakeven = _compute_breakeven_table(post_night, store_nights, users, fixed_per_sn)

    # 8. Promo-Code Forensics (SAVE15 / NIGHT15 / NONE x experiment group)
    promo_df = (
        post.groupby(["is_night", "experiment_group", "promo_code"], as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            gmv=("gmv", "sum"),
            discount=("discount", "sum"),
            delivery_fee=("delivery_fee", "sum"),
            variable_cm=("variable_cm", "sum"),
            refund_amount=("refund_amount", "sum"),
            refund_margin_reversal=("refund_margin_reversal", "sum"),
        )
    )
    grp_totals = promo_df.groupby(["is_night", "experiment_group"])["orders"].transform("sum")
    promo_df["segment"] = np.where(promo_df["is_night"], "Night", "Day")
    promo_df["share_of_arm_orders_pct"] = promo_df["orders"] / grp_totals * 100.0
    promo_df["aov"] = promo_df["gmv"] / promo_df["orders"]
    promo_df["avg_discount"] = promo_df["discount"] / promo_df["orders"]
    promo_df["var_cm_per_order"] = promo_df["variable_cm"] / promo_df["orders"]
    promo_df["var_cm_refrev_per_order"] = (
        promo_df["variable_cm"] - promo_df["refund_margin_reversal"]
    ) / promo_df["orders"]
    promo_df = promo_df.drop(columns=["is_night"]).sort_values(
        ["segment", "experiment_group", "promo_code"]
    )

    # 9. Five Policy Scenarios + 4-week city-retention rule
    scenarios, strong_cities = _compute_scenarios(post_night, store_nights, users, fixed_per_sn)
    city_week_rule, city_week_summary = _compute_city_week_rule(
        post_night, store_nights, users, fixed_per_sn
    )

    # 10. Overall Night Order Revenue Bridge (per order, for Waterfall chart)
    n_night = len(post_night)
    waterfall = pd.DataFrame(
        [
            ("Gross GMV", float(post_night["gmv"].sum() / n_night), "total"),
            ("Discounts", -float(post_night["discount"].sum() / n_night), "delta"),
            ("COGS (78%)", -float(0.78 * post_night["net_merchandise_value"].sum() / n_night), "delta"),
            ("Merch CM (22%)", float(post_night["merch_contribution"].sum() / n_night), "subtotal"),
            ("Delivery Fee", float(post_night["delivery_fee"].sum() / n_night), "delta"),
            ("Rider Cost", -float(post_night["rider_cost"].sum() / n_night), "delta"),
            ("Packaging", -float(post_night["packaging_cost"].sum() / n_night), "delta"),
            ("Variable CM", float(post_night["variable_cm"].sum() / n_night), "subtotal"),
            ("Refund Margin Rev.", -float(post_night["refund_margin_reversal"].sum() / n_night), "delta"),
            ("Fixed Store Cost", -float(total_fc_night / n_night), "delta"),
            ("Net CM / Order", float((post_night["variable_cm"].sum() - post_night["refund_margin_reversal"].sum() - total_fc_night) / n_night), "total"),
        ],
        columns=["step", "inr_per_order", "kind"],
    )

    if write_outputs:
        city_econ.to_csv(OUTPUTS_DIR / "city_economics.csv", index=False)
        store_econ.to_csv(OUTPUTS_DIR / "store_economics.csv", index=False)
        store_nights.to_csv(OUTPUTS_DIR / "store_night_economics.csv", index=False)
        hour_band_econ.to_csv(OUTPUTS_DIR / "hour_band_economics.csv", index=False)
        hourly_econ.to_csv(OUTPUTS_DIR / "hourly_economics.csv", index=False)
        hour_trimming.to_csv(OUTPUTS_DIR / "hour_trimming_scenarios.csv", index=False)
        refund_sens.to_csv(OUTPUTS_DIR / "refund_sensitivity.csv", index=False)
        breakeven.to_csv(OUTPUTS_DIR / "break_even.csv", index=False)
        promo_df.to_csv(OUTPUTS_DIR / "promo_economics.csv", index=False)
        scenarios.to_csv(OUTPUTS_DIR / "scenario_comparison.csv", index=False)
        city_week_rule.to_csv(OUTPUTS_DIR / "city_week_rule.csv", index=False)
        city_week_summary.to_csv(OUTPUTS_DIR / "city_week_rule_summary.csv", index=False)
        waterfall.to_csv(OUTPUTS_DIR / "night_revenue_bridge_per_order.csv", index=False)

    return {
        "city_economics": city_econ,
        "store_economics": store_econ,
        "store_nights": store_nights,
        "hour_band_economics": hour_band_econ,
        "hourly_economics": hourly_econ,
        "hour_trimming": hour_trimming,
        "refund_sensitivity": refund_sens,
        "breakeven": breakeven,
        "promo_economics": promo_df,
        "scenarios": scenarios,
        "strong_cities": strong_cities,
        "city_week_rule": city_week_rule,
        "city_week_summary": city_week_summary,
        "waterfall": waterfall,
    }


if __name__ == "__main__":
    res = run_economics_analysis(write_outputs=True)
    print("=== CITY NIGHT ECONOMICS ===")
    print(
        res["city_economics"][
            [
                "city", "orders", "var_cm_per_order", "loaded_cm_per_order_baseline",
                "loaded_cm_per_order_refrev", "total_cm_after_refrev",
                "breakeven_orders_paid_refrev", "avg_orders_per_store_night",
            ]
        ].round(2).to_string(index=False)
    )
    print("\n=== STRONG CITIES (Positive All-Paid Net) ===", res["strong_cities"])
    print("\n=== 5 SCENARIOS (8-WEEK TOTALS) ===")
    print(
        res["scenarios"][
            ["scenario", "night_orders", "variable_cm", "fixed_cost", "total_cm_after_refrev", "cm_per_order_after_refrev", "delta_vs_observed_refrev"]
        ].round(1).to_string(index=False)
    )
    print("\n=== 4-WEEK CITY RETENTION RULE ===")
    print(res["city_week_summary"].to_string(index=False))
    print("\n=== HOUR TRIMMING ===")
    print(res["hour_trimming"][["window", "night_orders", "net_cm_committed_fc", "net_cm_prorata_avoidable_fc"]].round(1).to_string(index=False))
    print("\n=== PROMO FORENSICS (NIGHT) ===")
    print(res["promo_economics"][res["promo_economics"]["segment"] == "Night"].round(2).to_string(index=False))
