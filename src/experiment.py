"""M4 — Randomized Free-Delivery Experiment Forensics & Causal Rigor.

Implements:
  - SRM chi-square check & pre-treatment covariate balance (SMD + p-values)
  - Full ITT outcomes across all 42,000 assigned users (zero-order users preserved)
  - City-stratified user-level bootstrap 95% CIs (5,000 reps, fixed seed) + two-sided p-values
  - Complete 42,000 x 8 user-week panel, weekly novelty CIs, user-clustered trend test
  - MDE / Statistical Power analysis (full 8 weeks & single-week Week 8)
  - SUTVA / congestion check, NIGHT15 promo-stacking check
  - Heterogeneous Treatment Effects (CATE) with Benjamini-Hochberg FDR correction
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from src.config import (
    BOOTSTRAP_REPS,
    OUTPUTS_DIR,
    RANDOM_SEED,
)
from src.metrics import load_canonical_tables


def _welch_pvalue(t_vals: np.ndarray, c_vals: np.ndarray) -> tuple[float, float]:
    res = stats.ttest_ind(t_vals, c_vals, equal_var=False, nan_policy="omit")
    return float(res.statistic), float(res.pvalue)


def _two_prop_z_pvalue(t_sum: float, t_n: int, c_sum: float, c_n: int) -> tuple[float, float]:
    p_pool = (t_sum + c_sum) / (t_n + c_n)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / t_n + 1.0 / c_n))
    if se == 0:
        return 0.0, 1.0
    z = (t_sum / t_n - c_sum / c_n) / se
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def _stratified_bootstrap_means(
    df: pd.DataFrame,
    metric_col: str,
    strata_col: str = "city",
    n_reps: int = BOOTSTRAP_REPS,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized city-stratified customer-level bootstrap returning (t_means, c_means)."""
    rng = np.random.default_rng(seed)
    n_total = len(df)
    t_sum_boot = np.zeros(n_reps, dtype=np.float64)
    c_sum_boot = np.zeros(n_reps, dtype=np.float64)
    n_t_total = 0
    n_c_total = 0

    for _, grp in df.groupby(strata_col, sort=True):
        t_vals = grp.loc[grp["experiment_group"] == "free_delivery", metric_col].to_numpy(dtype=np.float64)
        c_vals = grp.loc[grp["experiment_group"] == "control", metric_col].to_numpy(dtype=np.float64)
        nt, nc = len(t_vals), len(c_vals)
        n_t_total += nt
        n_c_total += nc

        # Process in chunks to keep RAM tiny & speed blazing fast
        chunk = 500
        for start in range(0, n_reps, chunk):
            end = min(start + chunk, n_reps)
            k = end - start
            t_idx = rng.integers(0, nt, size=(k, nt))
            c_idx = rng.integers(0, nc, size=(k, nc))
            t_sum_boot[start:end] += t_vals[t_idx].sum(axis=1)
            c_sum_boot[start:end] += c_vals[c_idx].sum(axis=1)

    assert n_t_total + n_c_total == n_total
    return t_sum_boot / n_t_total, c_sum_boot / n_c_total


def _simple_bootstrap_diff(
    t_vals: np.ndarray,
    c_vals: np.ndarray,
    n_reps: int = 3000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float, float]:
    """Unstratified user-level bootstrap for subgroups (diff CI lo/hi, rel lift lo/hi)."""
    rng = np.random.default_rng(seed)
    nt, nc = len(t_vals), len(c_vals)
    t_means = np.empty(n_reps, dtype=np.float64)
    c_means = np.empty(n_reps, dtype=np.float64)
    chunk = 500
    for start in range(0, n_reps, chunk):
        end = min(start + chunk, n_reps)
        k = end - start
        t_means[start:end] = t_vals[rng.integers(0, nt, size=(k, nt))].mean(axis=1)
        c_means[start:end] = c_vals[rng.integers(0, nc, size=(k, nc))].mean(axis=1)
    diffs = t_means - c_means
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    if (c_means > 0).all():
        lifts = (t_means - c_means) / c_means * 100.0
        l_lo, l_hi = np.percentile(lifts, [2.5, 97.5])
    else:
        l_lo, l_hi = np.nan, np.nan
    return float(d_lo), float(d_hi), float(l_lo), float(l_hi)


def _compute_mde(t_vals: np.ndarray, c_vals: np.ndarray, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Two-sided minimum detectable effect (80% power, alpha=0.05) given observed variance & N."""
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    nt, nc = len(t_vals), len(c_vals)
    se = np.sqrt(np.var(t_vals, ddof=1) / nt + np.var(c_vals, ddof=1) / nc)
    mde_abs = (z_alpha + z_beta) * se
    ctrl_mean = float(np.mean(c_vals))
    return {
        "n_free": nt,
        "n_control": nc,
        "control_mean": ctrl_mean,
        "se_diff": float(se),
        "mde_abs_80pct": float(mde_abs),
        "mde_rel_pct_80pct": float(mde_abs / ctrl_mean * 100.0) if ctrl_mean > 0 else np.nan,
    }


def _compute_balance(users: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """SRM check + pre-treatment covariate balance (SMD + two-sided p-value)."""
    vc = users["experiment_group"].value_counts()
    n_t, n_c = int(vc["free_delivery"]), int(vc["control"])
    chi2_srm, p_srm = stats.chisquare([n_t, n_c], f_exp=[(n_t + n_c) / 2, (n_t + n_c) / 2])
    srm = {
        "n_free_delivery": n_t,
        "n_control": n_c,
        "n_total": n_t + n_c,
        "free_share_pct": n_t / (n_t + n_c) * 100.0,
        "chi2_stat": float(chi2_srm),
        "p_value": float(p_srm),
        "srm_detected_p001": bool(p_srm < 0.001),
    }

    rows = []
    t_df = users[users["experiment_group"] == "free_delivery"]
    c_df = users[users["experiment_group"] == "control"]

    # Numeric pre-treatment covariates
    covs = [
        ("signup_tenure_days", "Signup tenure (days)", False),
        ("pre_active", "Pre-launch active share", False),
        ("pre_orders", "Pre-launch orders / user", False),
        ("pre_gmv", "Pre-launch GMV / user (₹)", False),
        ("pre_discount", "Pre-launch discount / user (₹)", False),
        ("pre_refund_amount", "Pre-launch refund / user (₹)", False),
        ("pre_aov", "Pre-launch AOV (active users, ₹)", True),
        ("pre_on_time_rate", "Pre-launch on-time rate (active users)", True),
    ]
    for col, label, active_only in covs:
        tv = t_df[col].dropna().astype(float).to_numpy()
        cv = c_df[col].dropna().astype(float).to_numpy()
        tm, cm = float(tv.mean()), float(cv.mean())
        pooled_sd = np.sqrt((np.var(tv, ddof=1) + np.var(cv, ddof=1)) / 2.0)
        smd = (tm - cm) / pooled_sd if pooled_sd > 0 else 0.0
        _, pval = _welch_pvalue(tv, cv)
        rows.append(
            {
                "covariate": label,
                "free_mean": tm,
                "control_mean": cm,
                "diff": tm - cm,
                "smd": float(smd),
                "abs_smd": float(abs(smd)),
                "p_value": pval,
                "balanced_smd_lt_0_1": bool(abs(smd) < 0.1),
            }
        )

    # City proportions
    for city in sorted(users["city"].unique()):
        tv = (t_df["city"] == city).astype(float).to_numpy()
        cv = (c_df["city"] == city).astype(float).to_numpy()
        tm, cm = float(tv.mean()), float(cv.mean())
        pooled_sd = np.sqrt((np.var(tv, ddof=1) + np.var(cv, ddof=1)) / 2.0)
        smd = (tm - cm) / pooled_sd if pooled_sd > 0 else 0.0
        _, pval = _two_prop_z_pvalue(tv.sum(), len(tv), cv.sum(), len(cv))
        rows.append(
            {
                "covariate": f"City: {city}",
                "free_mean": tm,
                "control_mean": cm,
                "diff": tm - cm,
                "smd": float(smd),
                "abs_smd": float(abs(smd)),
                "p_value": pval,
                "balanced_smd_lt_0_1": bool(abs(smd) < 0.1),
            }
        )

    return pd.DataFrame(rows), srm


def _build_user_outcomes(users: pd.DataFrame, post: pd.DataFrame) -> pd.DataFrame:
    """Left-join post-launch user-level outcomes onto ALL 42,000 assigned users."""
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    n_agg = post_night.groupby("customer_id", as_index=False).agg(
        night_orders=("order_id", "nunique"),
        night_gmv=("gmv", "sum"),
        night_discount=("discount", "sum"),
        night_delivery_fee=("delivery_fee", "sum"),
        night_net_revenue=("net_revenue", "sum"),
        night_variable_cm=("variable_cm", "sum"),
        night_var_cm_refrev=("variable_cm_after_refund_rev", "sum"),
        night_refund_amount=("refund_amount", "sum"),
    )
    d_agg = post_day.groupby("customer_id", as_index=False).agg(
        day_orders=("order_id", "nunique"),
        day_gmv=("gmv", "sum"),
        day_variable_cm=("variable_cm", "sum"),
        day_var_cm_refrev=("variable_cm_after_refund_rev", "sum"),
    )

    uo = users.merge(n_agg, on="customer_id", how="left", validate="1:1").merge(
        d_agg, on="customer_id", how="left", validate="1:1"
    )
    fill_cols = [c for c in n_agg.columns if c != "customer_id"] + [
        c for c in d_agg.columns if c != "customer_id"
    ]
    for col in fill_cols:
        uo[col] = uo[col].fillna(0.0)
    uo["night_orders"] = uo["night_orders"].astype(int)
    uo["day_orders"] = uo["day_orders"].astype(int)
    uo["total_orders"] = uo["night_orders"] + uo["day_orders"]
    uo["night_converted"] = (uo["night_orders"] >= 1).astype(float)
    uo["total_gmv"] = uo["night_gmv"] + uo["day_gmv"]
    uo["total_var_cm_refrev"] = uo["night_var_cm_refrev"] + uo["day_var_cm_refrev"]
    return uo


def run_experiment_analysis(
    n_reps: int = BOOTSTRAP_REPS,
    write_outputs: bool = True,
) -> dict:
    """Execute complete M4 randomized experiment analysis & forensics."""
    tables = load_canonical_tables()
    orders = tables["orders"]
    users = tables["users"]
    post = orders[orders["is_post_launch"]].copy()
    post_night = post[post["is_night"]].copy()

    # 1. SRM & Pre-treatment balance
    balance_df, srm = _compute_balance(users)

    # 2. User-level ITT outcomes (all 42,000 assigned users)
    uo = _build_user_outcomes(users, post)

    itt_specs = [
        ("night_orders", "Night orders / user (PRIMARY)", "orders/user", False),
        ("night_converted", "Night conversion (≥1 order)", "proportion", True),
        ("day_orders", "Day orders / user (spillover)", "orders/user", False),
        ("total_orders", "Total orders / user (day + night)", "orders/user", False),
        ("night_gmv", "Night GMV / user (₹)", "INR/user", False),
        ("total_gmv", "Total GMV / user (₹)", "INR/user", False),
        ("night_net_revenue", "Night net revenue / user (₹)", "INR/user", False),
        ("night_variable_cm", "Night variable CM / user (₹)", "INR/user", False),
        ("night_var_cm_refrev", "Night var. CM after refund rev. / user (₹)", "INR/user", False),
        ("total_var_cm_refrev", "Total var. CM after refund rev. / user (₹)", "INR/user", False),
    ]

    summary_rows = []
    for idx, (col, label, unit, is_prop) in enumerate(itt_specs):
        t_vals = uo.loc[uo["experiment_group"] == "free_delivery", col].to_numpy(dtype=np.float64)
        c_vals = uo.loc[uo["experiment_group"] == "control", col].to_numpy(dtype=np.float64)
        t_mean, c_mean = float(t_vals.mean()), float(c_vals.mean())
        diff = t_mean - c_mean
        rel_lift = diff / c_mean * 100.0 if c_mean != 0 else np.nan

        t_boot, c_boot = _stratified_bootstrap_means(
            uo, col, strata_col="city", n_reps=n_reps, seed=RANDOM_SEED + idx
        )
        d_boot = t_boot - c_boot
        d_lo, d_hi = np.percentile(d_boot, [2.5, 97.5])
        l_boot = (t_boot - c_boot) / c_boot * 100.0
        l_lo, l_hi = np.percentile(l_boot, [2.5, 97.5])
        # Two-sided bootstrap p-value around zero
        boot_p = float(2.0 * min(np.mean(d_boot <= 0), np.mean(d_boot >= 0)))

        if is_prop:
            stat, pval = _two_prop_z_pvalue(t_vals.sum(), len(t_vals), c_vals.sum(), len(c_vals))
            test_name = "Two-prop z-test"
        else:
            stat, pval = _welch_pvalue(t_vals, c_vals)
            test_name = "Welch t-test"

        summary_rows.append(
            {
                "metric": col,
                "label": label,
                "unit": unit,
                "estimand_type": "ITT (causal, n=42,000)",
                "n_free": int(len(t_vals)),
                "n_control": int(len(c_vals)),
                "free_mean": t_mean,
                "control_mean": c_mean,
                "abs_diff": diff,
                "abs_ci_low": float(d_lo),
                "abs_ci_high": float(d_hi),
                "rel_lift_pct": float(rel_lift),
                "rel_ci_low_pct": float(l_lo),
                "rel_ci_high_pct": float(l_hi),
                "test_name": test_name,
                "test_stat": stat,
                "p_value": pval,
                "bootstrap_p_value": boot_p,
                "significant_95": bool(d_lo > 0 or d_hi < 0),
            }
        )

    # Conditional / descriptive purchaser metrics (NOT unbiased ITT!)
    cond_rows = []
    for label, fn_val, unit in [
        ("Night AOV among purchasers (₹)", lambda d: d["gmv"].sum() / len(d), "INR/order"),
        ("Night freq among purchasers", lambda d: len(d) / d["customer_id"].nunique(), "orders/buyer"),
        ("Night repeat rate among buyers (%)", lambda d: (d.groupby("customer_id")["order_id"].nunique() >= 2).mean() * 100.0, "%"),
        ("Night refund rate (% of GMV)", lambda d: d["refund_amount"].sum() / d["gmv"].sum() * 100.0, "%"),
    ]:
        td = post_night[post_night["experiment_group"] == "free_delivery"]
        cd = post_night[post_night["experiment_group"] == "control"]
        tm, cm = float(fn_val(td)), float(fn_val(cd))
        cond_rows.append(
            {
                "metric": label,
                "unit": unit,
                "estimand_type": "Conditional / descriptive (selection possible)",
                "n_free_buyers": int(td["customer_id"].nunique()),
                "n_control_buyers": int(cd["customer_id"].nunique()),
                "free_value": tm,
                "control_value": cm,
                "abs_diff": tm - cm,
                "rel_diff_pct": (tm - cm) / cm * 100.0 if cm != 0 else np.nan,
            }
        )
    conditional_df = pd.DataFrame(cond_rows)
    exp_summary_df = pd.DataFrame(summary_rows)

    # 3. Complete 42,000 x 8 user-week panel & novelty analysis
    uw_obs = (
        post_night.groupby(["customer_id", "post_launch_week"], as_index=False)
        .agg(
            night_orders=("order_id", "nunique"),
            night_var_cm_refrev=("variable_cm_after_refund_rev", "sum"),
        )
    )
    uw_obs["post_launch_week"] = uw_obs["post_launch_week"].astype(int)

    all_weeks = list(range(1, 9))
    panel_idx = pd.MultiIndex.from_product(
        [users["customer_id"].tolist(), all_weeks],
        names=["customer_id", "post_launch_week"],
    )
    panel = (
        panel_idx.to_frame(index=False)
        .merge(users[["customer_id", "city", "experiment_group"]], on="customer_id", how="left", validate="m:1")
        .merge(uw_obs, on=["customer_id", "post_launch_week"], how="left", validate="1:1")
    )
    panel["night_orders"] = panel["night_orders"].fillna(0).astype(float)
    panel["night_var_cm_refrev"] = panel["night_var_cm_refrev"].fillna(0.0)
    panel["treated"] = (panel["experiment_group"] == "free_delivery").astype(int)
    panel["week_centered"] = panel["post_launch_week"] - 4.5

    weekly_rows = []
    for wk in all_weeks:
        wdf = panel[panel["post_launch_week"] == wk]
        tv = wdf.loc[wdf["treated"] == 1, "night_orders"].to_numpy()
        cv = wdf.loc[wdf["treated"] == 0, "night_orders"].to_numpy()
        t_mean, c_mean = float(tv.mean()), float(cv.mean())
        diff = t_mean - c_mean
        lift = diff / c_mean * 100.0
        _, pval = _welch_pvalue(tv, cv)
        t_b, c_b = _stratified_bootstrap_means(
            wdf, "night_orders", strata_col="city", n_reps=min(n_reps, 3000), seed=RANDOM_SEED + 100 + wk
        )
        d_lo, d_hi = np.percentile(t_b - c_b, [2.5, 97.5])
        l_lo, l_hi = np.percentile((t_b - c_b) / c_b * 100.0, [2.5, 97.5])

        # Also weekly variable CM/user diff
        tv_cm = wdf.loc[wdf["treated"] == 1, "night_var_cm_refrev"].to_numpy()
        cv_cm = wdf.loc[wdf["treated"] == 0, "night_var_cm_refrev"].to_numpy()
        weekly_rows.append(
            {
                "post_launch_week": wk,
                "calendar_week": wk + 8,
                "free_orders_per_user": t_mean,
                "control_orders_per_user": c_mean,
                "abs_diff": diff,
                "abs_ci_low": float(d_lo),
                "abs_ci_high": float(d_hi),
                "rel_lift_pct": float(lift),
                "rel_ci_low_pct": float(l_lo),
                "rel_ci_high_pct": float(l_hi),
                "p_value": pval,
                "significant_95": bool(d_lo > 0 or d_hi < 0),
                "free_var_cm_refrev_per_user": float(tv_cm.mean()),
                "control_var_cm_refrev_per_user": float(cv_cm.mean()),
                "cm_diff_per_user": float(tv_cm.mean() - cv_cm.mean()),
            }
        )
    weekly_df = pd.DataFrame(weekly_rows)

    # User-clustered OLS trend test (week FE absorbs main week_centered; include treated + treated:week_centered)
    trend_ord = smf.ols(
        "night_orders ~ treated + treated:week_centered + C(post_launch_week)", data=panel
    ).fit(cov_type="cluster", cov_kwds={"groups": panel["customer_id"]})
    trend_cm = smf.ols(
        "night_var_cm_refrev ~ treated + treated:week_centered + C(post_launch_week)", data=panel
    ).fit(cov_type="cluster", cov_kwds={"groups": panel["customer_id"]})

    trend_results = {
        "orders_interaction_coef": float(trend_ord.params["treated:week_centered"]),
        "orders_interaction_se": float(trend_ord.bse["treated:week_centered"]),
        "orders_interaction_pvalue": float(trend_ord.pvalues["treated:week_centered"]),
        "orders_main_treated_coef": float(trend_ord.params["treated"]),
        "orders_main_treated_pvalue": float(trend_ord.pvalues["treated"]),
        "cm_interaction_coef": float(trend_cm.params["treated:week_centered"]),
        "cm_interaction_se": float(trend_cm.bse["treated:week_centered"]),
        "cm_interaction_pvalue": float(trend_cm.pvalues["treated:week_centered"]),
        "n_panel_rows": int(len(panel)),
        "n_clusters_users": int(panel["customer_id"].nunique()),
        "note": "Linear trend test with week FE and customer-clustered SEs; diagnostic only alongside weekly bootstrap CIs.",
    }

    # 4. MDE / Power analysis (full 8 weeks vs Week 1 vs Week 8)
    mde_rows = []
    for lbl, tv, cv in [
        (
            "Full 8-Week Study (Night Orders/User)",
            uo.loc[uo["experiment_group"] == "free_delivery", "night_orders"].to_numpy(),
            uo.loc[uo["experiment_group"] == "control", "night_orders"].to_numpy(),
        ),
        (
            "Week 1 Only (Night Orders/User)",
            panel.loc[(panel["post_launch_week"] == 1) & (panel["treated"] == 1), "night_orders"].to_numpy(),
            panel.loc[(panel["post_launch_week"] == 1) & (panel["treated"] == 0), "night_orders"].to_numpy(),
        ),
        (
            "Week 8 Only (Night Orders/User)",
            panel.loc[(panel["post_launch_week"] == 8) & (panel["treated"] == 1), "night_orders"].to_numpy(),
            panel.loc[(panel["post_launch_week"] == 8) & (panel["treated"] == 0), "night_orders"].to_numpy(),
        ),
    ]:
        r = {"window": lbl}
        r.update(_compute_mde(tv, cv))
        mde_rows.append(r)
    mde_df = pd.DataFrame(mde_rows)

    # 5. SUTVA / Rider Congestion Check (does higher store-night volume slow control orders?)
    sn_load = post_night.groupby(["store_id", "local_date"], as_index=False).agg(
        sn_orders=("order_id", "nunique"),
        sn_free_share=("experiment_group", lambda s: (s == "free_delivery").mean()),
        sn_avg_del_min=("delivered_minutes", "mean"),
        sn_on_time_pct=("on_time", lambda s: s.mean() * 100.0),
    )
    ctrl_sn = (
        post_night[post_night["experiment_group"] == "control"]
        .groupby(["store_id", "local_date"], as_index=False)
        .agg(ctrl_avg_del_min=("delivered_minutes", "mean"), ctrl_on_time_pct=("on_time", lambda s: s.mean() * 100.0))
    )
    sn_sutva = sn_load.merge(ctrl_sn, on=["store_id", "local_date"], how="inner")
    r_vol_min, p_vol_min = stats.pearsonr(sn_sutva["sn_orders"], sn_sutva["ctrl_avg_del_min"])
    r_fs_min, p_fs_min = stats.pearsonr(sn_sutva["sn_free_share"], sn_sutva["ctrl_avg_del_min"])
    r_vol_ot, p_vol_ot = stats.pearsonr(sn_sutva["sn_orders"], sn_sutva["ctrl_on_time_pct"])

    sn_sutva["load_quartile"] = pd.qcut(sn_sutva["sn_orders"], 4, labels=["Q1 (Quiet)", "Q2", "Q3", "Q4 (Busy)"])
    sutva_df = sn_sutva.groupby("load_quartile", observed=True, as_index=False).agg(
        store_nights=("store_id", "count"),
        avg_sn_orders=("sn_orders", "mean"),
        avg_free_share_pct=("sn_free_share", lambda s: s.mean() * 100.0),
        ctrl_avg_delivered_min=("ctrl_avg_del_min", "mean"),
        ctrl_on_time_pct=("ctrl_on_time_pct", "mean"),
    )
    sutva_stats = {
        "r_orders_vs_ctrl_del_min": float(r_vol_min),
        "p_orders_vs_ctrl_del_min": float(p_vol_min),
        "r_free_share_vs_ctrl_del_min": float(r_fs_min),
        "p_free_share_vs_ctrl_del_min": float(p_fs_min),
        "r_orders_vs_ctrl_ontime": float(r_vol_ot),
        "p_orders_vs_ctrl_ontime": float(p_vol_ot),
        "congestion_signal_detected": bool(p_vol_min < 0.05 and r_vol_min > 0),
    }

    # 6. Promo-Stacking Check (NIGHT15 usage across free_delivery vs control)
    td_n = post_night[post_night["experiment_group"] == "free_delivery"]
    cd_n = post_night[post_night["experiment_group"] == "control"]
    t_promo = int((td_n["promo_code"] == "NIGHT15").sum())
    c_promo = int((cd_n["promo_code"] == "NIGHT15").sum())
    z_promo, p_promo = _two_prop_z_pvalue(t_promo, len(td_n), c_promo, len(cd_n))
    promo_check = pd.DataFrame(
        [
            {
                "check": "NIGHT15 redemption rate (night orders)",
                "free_delivery_pct": t_promo / len(td_n) * 100.0,
                "control_pct": c_promo / len(cd_n) * 100.0,
                "diff_pp": (t_promo / len(td_n) - c_promo / len(cd_n)) * 100.0,
                "free_count": t_promo,
                "free_orders": len(td_n),
                "control_count": c_promo,
                "control_orders": len(cd_n),
                "z_stat": z_promo,
                "p_value": p_promo,
                "free_double_subsidy_discount_inr": float(td_n.loc[td_n["promo_code"] == "NIGHT15", "discount"].sum()),
            }
        ]
    )

    # 7. Heterogeneous Treatment Effects (CATE) + Benjamini-Hochberg FDR
    cate_rows = []
    dims = [
        ("City", "city", ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]),
        ("Pre-Launch Segment", "pre_segment", ["Dormant (0)", "Light (1-2)", "Moderate (3-5)", "Heavy (6+)"]),
        ("Signup Tenure", "tenure_band", ["0-90d", "91-180d", "181-270d", "270d+"]),
    ]
    for dim_label, col_name, order_vals in dims:
        for seg_val in order_vals:
            sub = uo[uo[col_name] == seg_val]
            if len(sub) < 50:
                continue
            t_ord = sub.loc[sub["experiment_group"] == "free_delivery", "night_orders"].to_numpy(dtype=np.float64)
            c_ord = sub.loc[sub["experiment_group"] == "control", "night_orders"].to_numpy(dtype=np.float64)
            t_cm = sub.loc[sub["experiment_group"] == "free_delivery", "night_var_cm_refrev"].to_numpy(dtype=np.float64)
            c_cm = sub.loc[sub["experiment_group"] == "control", "night_var_cm_refrev"].to_numpy(dtype=np.float64)
            _, p_ord = _welch_pvalue(t_ord, c_ord)
            _, p_cm = _welch_pvalue(t_cm, c_cm)
            od_lo, od_hi, ol_lo, ol_hi = _simple_bootstrap_diff(t_ord, c_ord, n_reps=2000, seed=RANDOM_SEED + 300)
            cd_lo, cd_hi, _, _ = _simple_bootstrap_diff(t_cm, c_cm, n_reps=2000, seed=RANDOM_SEED + 400)
            cate_rows.append(
                {
                    "dimension": dim_label,
                    "segment": seg_val,
                    "n_users": int(len(sub)),
                    "control_orders_per_user": float(c_ord.mean()),
                    "free_orders_per_user": float(t_ord.mean()),
                    "orders_lift_pct": float((t_ord.mean() - c_ord.mean()) / c_ord.mean() * 100.0) if c_ord.mean() > 0 else np.nan,
                    "orders_lift_ci_low_pct": ol_lo,
                    "orders_lift_ci_high_pct": ol_hi,
                    "orders_p_raw": p_ord,
                    "cm_diff_per_user": float(t_cm.mean() - c_cm.mean()),
                    "cm_diff_ci_low": cd_lo,
                    "cm_diff_ci_high": cd_hi,
                    "cm_p_raw": p_cm,
                }
            )
    cate_df = pd.DataFrame(cate_rows)
    _, q_ord, _, _ = multipletests(cate_df["orders_p_raw"], alpha=0.05, method="fdr_bh")
    _, q_cm, _, _ = multipletests(cate_df["cm_p_raw"], alpha=0.05, method="fdr_bh")
    cate_df["orders_fdr_q"] = q_ord
    cate_df["orders_sig_fdr_05"] = q_ord < 0.05
    cate_df["cm_fdr_q"] = q_cm
    cate_df["cm_sig_fdr_05"] = q_cm < 0.05

    if write_outputs:
        balance_df.to_csv(OUTPUTS_DIR / "experiment_balance.csv", index=False)
        exp_summary_df.to_csv(OUTPUTS_DIR / "experiment_summary.csv", index=False)
        conditional_df.to_csv(OUTPUTS_DIR / "experiment_conditional.csv", index=False)
        weekly_df.to_csv(OUTPUTS_DIR / "weekly_experiment_effects.csv", index=False)
        mde_df.to_csv(OUTPUTS_DIR / "experiment_mde.csv", index=False)
        sutva_df.to_csv(OUTPUTS_DIR / "experiment_sutva_check.csv", index=False)
        promo_check.to_csv(OUTPUTS_DIR / "experiment_promo_check.csv", index=False)
        cate_df.to_csv(OUTPUTS_DIR / "experiment_cate_fdr.csv", index=False)
        with (OUTPUTS_DIR / "experiment_diagnostics.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "srm": srm,
                    "trend_test": trend_results,
                    "sutva_stats": sutva_stats,
                    "bootstrap_reps": n_reps,
                    "random_seed": RANDOM_SEED,
                },
                fh,
                indent=2,
            )

    return {
        "balance": balance_df,
        "srm": srm,
        "summary": exp_summary_df,
        "conditional": conditional_df,
        "weekly": weekly_df,
        "trend_results": trend_results,
        "mde": mde_df,
        "sutva": sutva_df,
        "sutva_stats": sutva_stats,
        "promo_check": promo_check,
        "cate": cate_df,
        "user_outcomes": uo,
    }


if __name__ == "__main__":
    res = run_experiment_analysis(write_outputs=True)
    print("=== SRM ===", res["srm"])
    print("\n=== BALANCE (max |SMD| = %.4f) ===" % res["balance"]["abs_smd"].max())
    print(res["balance"][["covariate", "free_mean", "control_mean", "smd", "p_value"]].round(4).to_string(index=False))
    print("\n=== ITT SUMMARY ===")
    print(
        res["summary"][
            ["label", "free_mean", "control_mean", "rel_lift_pct", "rel_ci_low_pct", "rel_ci_high_pct", "p_value", "significant_95"]
        ].round(4).to_string(index=False)
    )
    print("\n=== WEEKLY NOVELTY ===")
    print(
        res["weekly"][
            ["post_launch_week", "free_orders_per_user", "control_orders_per_user", "rel_lift_pct", "rel_ci_low_pct", "rel_ci_high_pct", "p_value", "cm_diff_per_user"]
        ].round(4).to_string(index=False)
    )
    print("\n=== TREND TEST ===", res["trend_results"])
    print("\n=== MDE (80% power, alpha=0.05) ===")
    print(res["mde"].round(4).to_string(index=False))
    print("\n=== SUTVA ===", res["sutva_stats"])
    print(res["sutva"].round(3).to_string(index=False))
    print("\n=== PROMO STACKING ===")
    print(res["promo_check"].round(4).to_string(index=False))
    print("\n=== CATE (BH-FDR) ===")
    print(
        res["cate"][
            ["dimension", "segment", "n_users", "orders_lift_pct", "orders_fdr_q", "orders_sig_fdr_05", "cm_diff_per_user", "cm_fdr_q", "cm_sig_fdr_05"]
        ].round(4).to_string(index=False)
    )
