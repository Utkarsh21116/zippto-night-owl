"""Bonus A (Daytime Halo vs. Selection Bias) & Bonus B (4-Week Demand Forecast + P&L Bridge).

All results strictly separate causal randomized comparisons from descriptive cohorts
and evaluate forecasts via rolling-origin backtesting (never random train/test splits).
"""

from __future__ import annotations

import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import OUTPUTS_DIR, load_cost_sheet
from src.metrics import load_canonical_tables

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def _run_bonus_a_daytime_halo(orders: pd.DataFrame, users: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compare daytime ordering of night adopters vs non-adopters + randomized waiver effect."""
    pre_day = orders[(~orders["is_post_launch"]) & (~orders["is_night"])]
    post_day = orders[orders["is_post_launch"] & (~orders["is_night"])]
    post_night = orders[orders["is_post_launch"] & orders["is_night"]]

    pre_d_agg = pre_day.groupby("customer_id", as_index=False).agg(
        pre_day_orders=("order_id", "nunique"),
        pre_day_gmv=("gmv", "sum"),
    )
    post_d_agg = post_day.groupby("customer_id", as_index=False).agg(
        post_day_orders=("order_id", "nunique"),
        post_day_gmv=("gmv", "sum"),
        post_day_var_cm_refrev=("variable_cm_after_refund_rev", "sum"),
    )
    post_n_agg = post_night.groupby("customer_id", as_index=False).agg(
        post_night_orders=("order_id", "nunique")
    )

    df = (
        users[["customer_id", "city", "experiment_group"]]
        .merge(pre_d_agg, on="customer_id", how="left")
        .merge(post_d_agg, on="customer_id", how="left")
        .merge(post_n_agg, on="customer_id", how="left")
    )
    for col in ("pre_day_orders", "pre_day_gmv", "post_day_orders", "post_day_gmv", "post_day_var_cm_refrev", "post_night_orders"):
        df[col] = df[col].fillna(0.0)
    df["is_night_adopter"] = df["post_night_orders"] >= 1
    df["delta_day_orders"] = df["post_day_orders"] - df["pre_day_orders"]
    df["delta_day_gmv"] = df["post_day_gmv"] - df["pre_day_gmv"]
    df["pct_change_day_orders"] = np.where(
        df["pre_day_orders"] > 0, df["delta_day_orders"] / df["pre_day_orders"] * 100.0, np.nan
    )

    # Part 1: Descriptive Cohort Comparison (explicitly non-causal!)
    cohort_rows = []
    for flag, label in [(True, "Night Adopters (>=1 night order)"), (False, "Non-Night Users (0 night orders)")]:
        sub = df[df["is_night_adopter"] == flag]
        cohort_rows.append(
            {
                "cohort": label,
                "users": int(len(sub)),
                "share_of_users_pct": float(len(sub) / len(df) * 100.0),
                "pre_day_orders_per_user": float(sub["pre_day_orders"].mean()),
                "post_day_orders_per_user": float(sub["post_day_orders"].mean()),
                "delta_day_orders_per_user": float(sub["delta_day_orders"].mean()),
                "rel_change_orders_pct": float(
                    (sub["post_day_orders"].mean() - sub["pre_day_orders"].mean())
                    / sub["pre_day_orders"].mean() * 100.0
                ),
                "pre_day_gmv_per_user": float(sub["pre_day_gmv"].mean()),
                "post_day_gmv_per_user": float(sub["post_day_gmv"].mean()),
                "delta_day_gmv_per_user": float(sub["delta_day_gmv"].mean()),
                "rel_change_gmv_pct": float(
                    (sub["post_day_gmv"].mean() - sub["pre_day_gmv"].mean())
                    / sub["pre_day_gmv"].mean() * 100.0
                ),
                "estimand_note": "Descriptive — NOT causal (self-selected adopters; no untreated launch city)",
            }
        )
    cohort_df = pd.DataFrame(cohort_rows)

    # Simple descriptive DiD-style comparison (difference in pre->post delta)
    ad = df[df["is_night_adopter"]]
    na = df[~df["is_night_adopter"]]
    t_did, p_did = stats.ttest_ind(ad["delta_day_orders"], na["delta_day_orders"], equal_var=False)
    t_pre, p_pre = stats.ttest_ind(ad["pre_day_orders"], na["pre_day_orders"], equal_var=False)
    halo_summary = {
        "pre_launch_ratio_adopters_vs_non": float(ad["pre_day_orders"].mean() / na["pre_day_orders"].mean()),
        "post_launch_ratio_adopters_vs_non": float(ad["post_day_orders"].mean() / na["post_day_orders"].mean()),
        "pre_launch_diff_orders": float(ad["pre_day_orders"].mean() - na["pre_day_orders"].mean()),
        "pre_launch_diff_pvalue": float(p_pre),
        "did_delta_diff_orders": float(ad["delta_day_orders"].mean() - na["delta_day_orders"].mean()),
        "did_delta_pvalue": float(p_did),
        "avg_post_night_orders_among_adopters": float(ad["post_night_orders"].mean()),
    }

    # Part 2: Causal Randomized Fee-Waiver Effect on Daytime (ITT, n=42,000)
    causal_rows = []
    for col, lbl in [
        ("post_day_orders", "Post-launch day orders / user"),
        ("post_day_gmv", "Post-launch day GMV / user (₹)"),
        ("post_day_var_cm_refrev", "Post-launch day var. CM (refrev) / user (₹)"),
        ("delta_day_orders", "Pre→Post Δ day orders / user (DiD check)"),
    ]:
        tv = df.loc[df["experiment_group"] == "free_delivery", col].to_numpy()
        cv = df.loc[df["experiment_group"] == "control", col].to_numpy()
        res = stats.ttest_ind(tv, cv, equal_var=False)
        se = np.sqrt(np.var(tv, ddof=1) / len(tv) + np.var(cv, ddof=1) / len(cv))
        diff = float(tv.mean() - cv.mean())
        causal_rows.append(
            {
                "metric": lbl,
                "free_mean": float(tv.mean()),
                "control_mean": float(cv.mean()),
                "abs_diff": diff,
                "ci_low_95": diff - 1.96 * se,
                "ci_high_95": diff + 1.96 * se,
                "rel_lift_pct": float(diff / cv.mean() * 100.0) if cv.mean() != 0 else np.nan,
                "p_value": float(res.pvalue),
                "significant_95": bool(res.pvalue < 0.05),
                "estimand": "Causal ITT (randomized fee waiver, n=42,000)",
            }
        )
    causal_df = pd.DataFrame(causal_rows)

    return cohort_df, causal_df, halo_summary


def _forecast_model(train_y: np.ndarray, train_dates: pd.DatetimeIndex, horizon: int, model_name: str) -> np.ndarray:
    """Fit a single forecasting model on training daily series and predict next `horizon` days."""
    n = len(train_y)
    if model_name == "Seasonal Naive (t-7)":
        last_week = train_y[-7:]
        reps = int(np.ceil(horizon / 7))
        return np.tile(last_week, reps)[:horizon]
    if model_name == "7-Day Moving Average":
        val = float(np.mean(train_y[-7:]))
        return np.full(horizon, val)
    if model_name == "OLS Weekday + Trend":
        tdf = pd.DataFrame({"y": train_y, "t": np.arange(n), "dow": train_dates.dayofweek})
        fit = smf.ols("y ~ t + C(dow)", data=tdf).fit()
        fut_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        fdf = pd.DataFrame({"t": np.arange(n, n + horizon), "dow": fut_dates.dayofweek})
        return np.maximum(0.0, fit.predict(fdf).to_numpy())
    if model_name == "Holt-Winters (Add. Weekly)":
        fit = ExponentialSmoothing(
            train_y,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        return np.maximum(0.0, np.asarray(fit.forecast(horizon), dtype=float))
    raise ValueError(f"Unknown model: {model_name}")


def _run_bonus_b_forecast(orders: pd.DataFrame, store_nights: pd.DataFrame) -> dict:
    """Rolling-origin backtest + 28-day daily night order forecast + P&L bridge."""
    post_night = orders[orders["is_post_launch"] & orders["is_night"]].copy()
    daily_idx = pd.date_range("2026-09-28", "2026-11-22", freq="D")
    daily = (
        post_night.groupby("local_date")["order_id"]
        .nunique()
        .reindex(daily_idx.date, fill_value=0)
    )
    y = daily.to_numpy(dtype=float)

    # Naive 7-day seasonal scale for MASE
    mase_denom = float(np.mean(np.abs(y[7:] - y[:-7])))

    models = [
        "Seasonal Naive (t-7)",
        "7-Day Moving Average",
        "OLS Weekday + Trend",
        "Holt-Winters (Add. Weekly)",
    ]
    # 2 rolling 7-day forecast origins (strictly out-of-sample, no random splits!)
    origins = [(42, 7), (49, 7)]
    bt_rows = []
    resid_by_model = {m: [] for m in models}
    for m in models:
        all_actual, all_pred = [], []
        for split, h in origins:
            tr_y = y[:split]
            tr_d = daily_idx[:split]
            te_y = y[split : split + h]
            pr = _forecast_model(tr_y, tr_d, h, m)
            all_actual.extend(te_y.tolist())
            all_pred.extend(pr.tolist())
            resid_by_model[m].extend((te_y - pr).tolist())
        act = np.array(all_actual)
        prd = np.array(all_pred)
        mae = float(np.mean(np.abs(act - prd)))
        rmse = float(np.sqrt(np.mean((act - prd) ** 2)))
        mape = float(np.mean(np.abs(act - prd) / act) * 100.0)
        mase = mae / mase_denom if mase_denom > 0 else np.nan
        bt_rows.append(
            {
                "model": m,
                "origins_evaluated": len(origins),
                "test_days": len(act),
                "mae": mae,
                "rmse": rmse,
                "mape_pct": mape,
                "mase": mase,
            }
        )
    bt_df = pd.DataFrame(bt_rows).sort_values("mae", ascending=True).reset_index(drop=True)
    winner = str(bt_df.loc[0, "model"])
    winner_resid_sd = float(np.std(resid_by_model[winner], ddof=1))

    # Fit winning model on all 56 days and forecast next 28 days (2026-11-23 -> 2026-12-20)
    horizon = 28
    fut_dates = pd.date_range(daily_idx[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    point_fc = _forecast_model(y, daily_idx, horizon, winner)
    # Mild horizon uncertainty expansion sqrt(1 + 0.03 * week_idx)
    h_scale = np.sqrt(1.0 + 0.03 * ((np.arange(horizon) // 7)))
    se_h = winner_resid_sd * h_scale

    hist_df = pd.DataFrame(
        {
            "date": daily_idx.date,
            "kind": "Observed",
            "orders": y,
            "lo_80": np.nan,
            "hi_80": np.nan,
            "lo_95": np.nan,
            "hi_95": np.nan,
        }
    )
    fc_df = pd.DataFrame(
        {
            "date": fut_dates.date,
            "kind": "Forecast",
            "orders": point_fc,
            "lo_80": np.maximum(0.0, point_fc - 1.2816 * se_h),
            "hi_80": point_fc + 1.2816 * se_h,
            "lo_95": np.maximum(0.0, point_fc - 1.96 * se_h),
            "hi_95": point_fc + 1.96 * se_h,
        }
    )
    full_fc_df = pd.concat([hist_df, fc_df], ignore_index=True)

    # Forecast-to-P&L Bridge (next 28 days, 16 stores * 28 nights = 448 store-nights)
    cost_sheet = load_cost_sheet()
    fc_per_sn = cost_sheet["night_store_cost_per_store_per_night_inr"]
    sn_28_all = 16 * 28
    sn_28_blr = 4 * 28

    obs_vcm_ref = float(post_night["variable_cm_after_refund_rev"].mean())
    ctrl_vcm_ref = float(
        post_night.loc[post_night["experiment_group"] == "control", "variable_cm_after_refund_rev"].mean()
    )
    free_vcm_ref = float(
        post_night.loc[post_night["experiment_group"] == "free_delivery", "variable_cm_after_refund_rev"].mean()
    )
    ctrl_total = len(post_night[post_night["experiment_group"] == "control"])
    free_total = len(post_night[post_night["experiment_group"] == "free_delivery"])
    obs_total = len(post_night)
    # Scaling factor from observed 50/50 demand to city/policy share (derived from experiment!)
    paid_scale = (2.0 * ctrl_total) / obs_total
    free_scale = (2.0 * free_total) / obs_total
    blr_ctrl_share = (
        len(post_night[(post_night["city"] == "Bengaluru") & (post_night["experiment_group"] == "control")])
        / ctrl_total
    )
    blr_vcm_ref = float(
        post_night.loc[
            (post_night["city"] == "Bengaluru") & (post_night["experiment_group"] == "control"),
            "variable_cm_after_refund_rev",
        ].mean()
    )

    tot_pt = float(fc_df["orders"].sum())
    # Daily errors sum with sqrt(28) variance propagation under independent residual assumption
    agg_sd_95 = 1.96 * winner_resid_sd * np.sqrt(28.0)
    tot_lo95 = max(0.0, tot_pt - agg_sd_95)
    tot_hi95 = tot_pt + agg_sd_95

    pnl_rows = []
    for label, scale, vcm_unit, n_sn in [
        ("Observed Mix (4 cities, ~50/50)", 1.0, obs_vcm_ref, sn_28_all),
        ("All Paid (4 cities, ₹25 fee)", paid_scale, ctrl_vcm_ref, sn_28_all),
        ("All Free (4 cities, ₹0 fee)", free_scale, free_vcm_ref, sn_28_all),
        ("Bengaluru Only (Paid, avoidable FC)", paid_scale * blr_ctrl_share, blr_vcm_ref, sn_28_blr),
    ]:
        fixed_28 = n_sn * fc_per_sn
        pnl_rows.append(
            {
                "policy": label,
                "projected_orders_4wk": tot_pt * scale,
                "projected_orders_lo95": tot_lo95 * scale,
                "projected_orders_hi95": tot_hi95 * scale,
                "fixed_cost_4wk": fixed_28,
                "net_cm_4wk_point": tot_pt * scale * vcm_unit - fixed_28,
                "net_cm_4wk_lo95": tot_lo95 * scale * vcm_unit - fixed_28,
                "net_cm_4wk_hi95": tot_hi95 * scale * vcm_unit - fixed_28,
            }
        )
    pnl_df = pd.DataFrame(pnl_rows)

    # Also day-of-week profile for insight table
    dow_df = (
        pd.DataFrame({"date": daily_idx, "orders": y})
        .assign(dow_num=lambda d: d["date"].dt.dayofweek, dow=lambda d: d["date"].dt.day_name())
        .groupby(["dow_num", "dow"], as_index=False)["orders"]
        .agg(["mean", "min", "max"])
        .reset_index()
        .sort_values("dow_num")
    )

    return {
        "backtest": bt_df,
        "winner": winner,
        "winner_resid_sd": winner_resid_sd,
        "forecast_full": full_fc_df,
        "forecast_pnl_bridge": pnl_df,
        "dow_profile": dow_df,
        "total_4wk_point_orders": tot_pt,
    }


def run_bonus_analysis(write_outputs: bool = True) -> dict:
    tables = load_canonical_tables()
    orders = tables["orders"]
    users = tables["users"]
    store_nights = tables["store_nights"]

    cohort_df, causal_df, halo_summary = _run_bonus_a_daytime_halo(orders, users)
    fc = _run_bonus_b_forecast(orders, store_nights)

    if write_outputs:
        cohort_df.to_csv(OUTPUTS_DIR / "bonus_daytime_halo_descriptive.csv", index=False)
        causal_df.to_csv(OUTPUTS_DIR / "bonus_daytime_halo_causal.csv", index=False)
        fc["backtest"].to_csv(OUTPUTS_DIR / "bonus_forecast_backtest.csv", index=False)
        fc["forecast_full"].to_csv(OUTPUTS_DIR / "bonus_forecast_4wk.csv", index=False)
        fc["forecast_pnl_bridge"].to_csv(OUTPUTS_DIR / "bonus_forecast_pnl_bridge.csv", index=False)
        with (OUTPUTS_DIR / "bonus_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "halo": halo_summary,
                    "forecast_winner": fc["winner"],
                    "forecast_resid_sd": fc["winner_resid_sd"],
                    "total_4wk_point_orders": fc["total_4wk_point_orders"],
                },
                fh,
                indent=2,
            )

    return {
        "halo_descriptive": cohort_df,
        "halo_causal": causal_df,
        "halo_summary": halo_summary,
        "forecast": fc,
    }


if __name__ == "__main__":
    res = run_bonus_analysis(write_outputs=True)
    print("=== BONUS A: DESCRIPTIVE COHORT (NON-CAUSAL) ===")
    print(res["halo_descriptive"].round(3).to_string(index=False))
    print("\n=== BONUS A SUMMARY ===", res["halo_summary"])
    print("\n=== BONUS A: CAUSAL WAIVER EFFECT ON DAY ===")
    print(res["halo_causal"].round(4).to_string(index=False))
    print("\n=== BONUS B: ROLLING-ORIGIN BACKTEST ===")
    print(res["forecast"]["backtest"].round(3).to_string(index=False))
    print("\nWinner:", res["forecast"]["winner"], "| Total 4-wk point orders:", round(res["forecast"]["total_4wk_point_orders"], 1))
    print("\n=== BONUS B: 4-WK FORECAST-TO-P&L BRIDGE ===")
    print(res["forecast"]["forecast_pnl_bridge"].round(1).to_string(index=False))
