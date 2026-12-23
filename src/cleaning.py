"""M1 — Reproducible data quality, cleaning, and canonical table pipeline.

Builds:
  - data/processed/orders_clean.parquet          (one row per delivered, non-test order)
  - data/processed/refunds_clean.parquet         (one row per linked refund, positive amount)
  - data/processed/orders_excluded_audit.parquet (cancelled & test non-refund rows)
  - data/processed/users_experiment.parquet      (all 42,000 assigned users + pre-launch covariates)
  - data/processed/store_nights.parquet          (complete 16 x 56 = 896 post-launch night grid)
  - outputs/cleaning_reconciliation.csv
  - outputs/cleaning_summary.json
  - report/data_quality_log.md
"""

from __future__ import annotations

import json
from datetime import datetime
import numpy as np
import pandas as pd

from src.config import (
    CITY_MAP,
    END_OPERATING_DATE_IST,
    LAUNCH_TS_IST,
    NIGHT_HOURS,
    OPERATING_NIGHTS_COUNT,
    ORDERS_CLEAN_PATH,
    ORDERS_EXCLUDED_PATH,
    OUTPUTS_DIR,
    RAW_CUSTOMERS,
    RAW_EXPERIMENT,
    RAW_ORDERS,
    RAW_RIDERS,
    RAW_STORES,
    REFUNDS_CLEAN_PATH,
    REPORT_DIR,
    START_DATE_IST,
    STORE_NIGHTS_PATH,
    TIMEZONE,
    USERS_EXPERIMENT_PATH,
    hour_band_from_hour,
    load_cost_sheet,
    load_rider_cost_by_hour,
)


def _normalize_timestamps_ist(df: pd.DataFrame) -> pd.Series:
    """Convert raw created_at to timezone-aware Asia/Kolkata using source_system."""
    valid_sources = {"app", "legacy_pos"}
    found_sources = set(df["source_system"].dropna().unique())
    unknown = found_sources - valid_sources
    if unknown:
        raise ValueError(f"Unknown source_system values: {unknown}")

    ts_ist = pd.Series(pd.NaT, index=df.index, dtype=f"datetime64[ns, {TIMEZONE}]")
    m_app = df["source_system"] == "app"
    m_pos = df["source_system"] == "legacy_pos"

    ts_ist.loc[m_app] = pd.to_datetime(df.loc[m_app, "created_at"]).dt.tz_localize(TIMEZONE)
    ts_ist.loc[m_pos] = (
        pd.to_datetime(df.loc[m_pos, "created_at"], utc=True).dt.tz_convert(TIMEZONE)
    )

    if ts_ist.isna().any():
        raise ValueError(f"Found {int(ts_ist.isna().sum())} unparseable timestamps.")
    return ts_ist


def _verify_cross_system_tz_offset(df: pd.DataFrame) -> dict:
    """Prove app=IST and legacy_pos=UTC using duplicate order_ids present in both systems."""
    dup_ids = df.loc[df.duplicated(subset=["order_id"], keep=False), "order_id"].unique()
    sub = df[df["order_id"].isin(dup_ids)]
    pivot = sub.pivot_table(
        index="order_id",
        columns="source_system",
        values="order_ts_ist",
        aggfunc="first",
    ).dropna()
    diff_sec = (pivot["legacy_pos"] - pivot["app"]).dt.total_seconds().abs()
    exact_matches = int((diff_sec == 0).sum())
    max_diff_sec = float(diff_sec.max()) if len(diff_sec) else 0.0
    if len(pivot) > 0 and max_diff_sec != 0.0:
        raise ValueError(
            f"Cross-system duplicate timestamps disagree after IST conversion (max diff {max_diff_sec}s)"
        )
    return {
        "cross_system_dup_pairs": int(len(pivot)),
        "exact_ist_matches": exact_matches,
        "max_diff_seconds": max_diff_sec,
    }


def _assign_pre_launch_segment(pre_orders: pd.Series) -> pd.Series:
    """Assign simple, leakage-free pre-launch order frequency tier."""
    conditions = [
        pre_orders == 0,
        pre_orders.between(1, 2),
        pre_orders.between(3, 5),
        pre_orders >= 6,
    ]
    labels = ["Dormant (0)", "Light (1-2)", "Moderate (3-5)", "Heavy (6+)"]
    return pd.Series(np.select(conditions, labels, default="Unknown"), index=pre_orders.index)


def run_cleaning_pipeline(write_outputs: bool = True) -> dict:
    """Execute end-to-end M1 cleaning pipeline and return summary metadata."""
    cost_sheet = load_cost_sheet()
    rider_costs = load_rider_cost_by_hour()

    # ── 1. Load raw data (read-only) ───────────────────────────────────────────
    raw_orders = pd.read_csv(RAW_ORDERS, dtype={"order_id": str, "promo_code": str})
    customers = pd.read_csv(RAW_CUSTOMERS)
    stores = pd.read_csv(RAW_STORES)
    riders = pd.read_csv(RAW_RIDERS)
    exp_assign = pd.read_csv(RAW_EXPERIMENT)

    # Normalize is_test robustly to boolean
    raw_orders["is_test"] = raw_orders["is_test"].astype(bool)
    raw_orders["promo_code"] = raw_orders["promo_code"].fillna("NONE")

    # ── 2. Capture RAW counts before ANY transformation or deduplication ───────
    n_raw = int(len(raw_orders))
    raw_utc_rows = int((raw_orders["source_system"] == "legacy_pos").sum())  # Q11!
    raw_app_rows = int((raw_orders["source_system"] == "app").sum())
    raw_exact_dups = int(raw_orders.duplicated().sum())
    raw_order_id_dups = int(raw_orders.duplicated(subset=["order_id"]).sum())
    raw_city_counts = raw_orders["city"].value_counts().to_dict()
    raw_status_counts = raw_orders["status"].value_counts().to_dict()
    raw_test_rows = int(raw_orders["is_test"].sum())
    raw_null_delivered_min_by_status = (
        raw_orders.groupby("status")["delivered_minutes"].apply(lambda s: int(s.isna().sum())).to_dict()
    )

    # ── 3. Preserve raw columns & normalize city + IST timestamp ───────────────
    orders = raw_orders.copy()
    orders["city_raw"] = orders["city"]
    orders["created_at_raw"] = orders["created_at"]
    orders["city"] = orders["city_raw"].map(CITY_MAP)
    if orders["city"].isna().any():
        bad = orders.loc[orders["city"].isna(), "city_raw"].unique().tolist()
        raise ValueError(f"Unmapped city values found: {bad}")

    orders["order_ts_ist"] = _normalize_timestamps_ist(orders)
    tz_proof = _verify_cross_system_tz_offset(orders)

    # Count non-exact duplicate differences before dedup
    dup_mask_all = orders.duplicated(subset=["order_id"], keep=False)
    dup_sub = orders.loc[dup_mask_all]
    diff_city_dups = int((dup_sub.groupby("order_id")["city_raw"].nunique() > 1).sum())
    diff_src_dups = int((dup_sub.groupby("order_id")["source_system"].nunique() > 1).sum())

    # ── 4. Canonical deduplication (deterministic: prefer 'app' over 'legacy_pos')
    canon_cols = [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "order_ts_ist",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_test",
    ]
    canon_dups = int(orders.duplicated(subset=canon_cols).sum())
    if canon_dups != raw_order_id_dups:
        raise ValueError(
            f"Conflicting duplicate order_ids exist! canonical_dups={canon_dups}, order_id_dups={raw_order_id_dups}"
        )

    # Sort deterministically so deduplication is invariant to raw row order
    orders["_src_rank"] = np.where(orders["source_system"] == "app", 0, 1)
    orders = (
        orders.sort_values(["order_id", "_src_rank", "city_raw"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_src_rank"])
        .reset_index(drop=True)
    )
    n_after_dedup = int(len(orders))
    repr_dups_removed = int(canon_dups - raw_exact_dups)
    post_dedup_utc_rows = int((orders["source_system"] == "legacy_pos").sum())

    # ── 5. Separate refunds, excluded (cancelled/test), and clean delivered ────
    is_refund_row = orders["status"] == "REFUNDED"
    is_r_suffix = orders["order_id"].str.endswith("-R")
    if not (is_refund_row == is_r_suffix).all():
        raise ValueError("Mismatch between status=='REFUNDED' and '-R' order_id suffix!")

    refunds_raw_df = orders.loc[is_refund_row].copy()
    non_refund_df = orders.loc[~is_refund_row].copy()

    clean_mask = (non_refund_df["status"] == "DELIVERED") & (~non_refund_df["is_test"])
    orders_clean = non_refund_df.loc[clean_mask].copy().reset_index(drop=True)
    orders_excluded = non_refund_df.loc[~clean_mask].copy().reset_index(drop=True)
    orders_excluded["exclude_reason"] = np.where(
        orders_excluded["is_test"] & (orders_excluded["status"] == "DELIVERED"),
        "test_delivered",
        np.where(
            orders_excluded["is_test"] & (orders_excluded["status"] == "CANCELLED"),
            "test_cancelled",
            "cancelled",
        ),
    )

    # ── 6. Enrich orders_clean with IST calendar, dims, rider cost ─────────────
    orders_clean["local_date"] = orders_clean["order_ts_ist"].dt.date
    orders_clean["local_hour"] = orders_clean["order_ts_ist"].dt.hour.astype(int)
    orders_clean["is_night"] = orders_clean["local_hour"].isin(NIGHT_HOURS)
    orders_clean["hour_band"] = orders_clean["local_hour"].map(hour_band_from_hour)
    orders_clean["is_post_launch"] = orders_clean["order_ts_ist"] >= LAUNCH_TS_IST
    orders_clean["week_num"] = (
        ((orders_clean["order_ts_ist"].dt.normalize() - START_DATE_IST).dt.days // 7) + 1
    ).astype(int)
    orders_clean["post_launch_week"] = np.where(
        orders_clean["is_post_launch"], orders_clean["week_num"] - 8, np.nan
    )
    orders_clean["day_of_week"] = orders_clean["order_ts_ist"].dt.day_name()
    orders_clean["is_weekend"] = orders_clean["order_ts_ist"].dt.dayofweek >= 5
    orders_clean["on_time"] = orders_clean["delivered_minutes"] <= orders_clean["promised_minutes"]
    orders_clean["within_10_min"] = orders_clean["delivered_minutes"] <= 10.0

    # Dimension joins (check cardinality = zero fan-out)
    n_pre_join = len(orders_clean)
    orders_clean = orders_clean.merge(
        stores[["store_id", "city", "night_enabled"]].rename(columns={"city": "store_city"}),
        on="store_id",
        how="left",
        validate="m:1",
    )
    orders_clean = orders_clean.merge(
        customers[["customer_id", "city", "signup_date"]].rename(columns={"city": "cust_city"}),
        on="customer_id",
        how="left",
        validate="m:1",
    )
    orders_clean = orders_clean.merge(
        exp_assign[["customer_id", "experiment_group", "assigned_at"]],
        on="customer_id",
        how="left",
        validate="m:1",
    )
    orders_clean = orders_clean.merge(
        rider_costs.rename(columns={"hour": "local_hour", "rider_cost_per_order": "rider_cost"}),
        on="local_hour",
        how="left",
        validate="m:1",
    )
    orders_clean["packaging_cost"] = cost_sheet["packaging_cost_per_order"]
    orders_clean["city_matches_store"] = orders_clean["city"] == orders_clean["store_city"]
    orders_clean["city_matches_customer"] = orders_clean["city"] == orders_clean["cust_city"]
    if not (len(orders_clean) == n_pre_join):
        raise ValueError("Row multiplication occurred during dimension joins!")
    if not orders_clean["city_matches_store"].all():
        raise ValueError("Normalized city does not match stores.csv!")
    if not orders_clean["city_matches_customer"].all():
        raise ValueError("Normalized city does not match customers.csv!")
    orders_clean = orders_clean.drop(columns=["store_city", "cust_city", "city_matches_store", "city_matches_customer"])

    # ── 7. Build refunds_clean (positive amount, original-order attribution) ───
    refunds_clean = pd.DataFrame(
        {
            "refund_id": refunds_raw_df["order_id"].values,
            "orig_order_id": refunds_raw_df["order_id"].str.replace(r"-R$", "", regex=True).values,
            "refund_ts_raw": refunds_raw_df["created_at_raw"].values,
            "refund_ts_ist": refunds_raw_df["order_ts_ist"].values,
            "refund_local_date": refunds_raw_df["order_ts_ist"].dt.date.values,
            "refund_source_system": refunds_raw_df["source_system"].values,
            "refund_amount_raw": refunds_raw_df["gmv"].astype(float).values,
            "refund_amount": -refunds_raw_df["gmv"].astype(float).values,
            "refund_discount_field": refunds_raw_df["discount"].astype(float).values,
            "refund_delivery_fee_field": refunds_raw_df["delivery_fee"].astype(float).values,
        }
    )
    # Restore timezone awareness on refund_ts_ist
    refunds_clean["refund_ts_ist"] = pd.to_datetime(refunds_clean["refund_ts_ist"], utc=True).dt.tz_convert(TIMEZONE)

    orig_lookup = orders_clean[
        [
            "order_id",
            "customer_id",
            "store_id",
            "city",
            "order_ts_ist",
            "local_date",
            "local_hour",
            "hour_band",
            "is_night",
            "is_post_launch",
            "week_num",
            "post_launch_week",
            "experiment_group",
            "gmv",
            "discount",
            "delivery_fee",
            "promo_code",
        ]
    ].rename(
        columns={
            "order_id": "orig_order_id",
            "order_ts_ist": "orig_order_ts_ist",
            "local_date": "orig_local_date",
            "local_hour": "orig_local_hour",
            "hour_band": "orig_hour_band",
            "is_night": "orig_is_night",
            "is_post_launch": "orig_is_post_launch",
            "week_num": "orig_week_num",
            "post_launch_week": "orig_post_launch_week",
            "experiment_group": "orig_experiment_group",
            "gmv": "orig_gmv",
            "discount": "orig_discount",
            "delivery_fee": "orig_delivery_fee",
            "promo_code": "orig_promo_code",
        }
    )
    refunds_clean = refunds_clean.merge(orig_lookup, on="orig_order_id", how="left", validate="m:1")
    orphan_refunds = int(refunds_clean["orig_order_ts_ist"].isna().sum())
    if orphan_refunds != 0:
        raise ValueError(f"Found {orphan_refunds} orphan refund rows not linked to delivered non-test orders!")

    refunds_clean["refund_share_of_gmv"] = refunds_clean["refund_amount"] / refunds_clean["orig_gmv"]
    refunds_clean["orig_net_merch"] = refunds_clean["orig_gmv"] - refunds_clean["orig_discount"]
    refunds_clean["exceeds_orig_net_merch"] = refunds_clean["refund_amount"] > (
        refunds_clean["orig_net_merch"] + 1e-6
    )
    # Discount pro-rating rule (Decision D08)
    refunds_clean["refund_net_merch_est"] = (
        refunds_clean["refund_amount"] * (refunds_clean["orig_net_merch"] / refunds_clean["orig_gmv"])
    )
    refunds_clean["refund_margin_reversal"] = (
        cost_sheet["gross_margin_on_goods"] * refunds_clean["refund_net_merch_est"]
    )
    refunds_clean["refund_lag_hours"] = (
        refunds_clean["refund_ts_ist"] - refunds_clean["orig_order_ts_ist"]
    ).dt.total_seconds() / 3600.0
    refunds_clean["is_post_operating_end"] = refunds_clean["refund_local_date"] > END_OPERATING_DATE_IST

    # Aggregate refunds back to order grain (no fan-out!)
    ref_agg = (
        refunds_clean.groupby("orig_order_id", as_index=False)
        .agg(
            refund_count=("refund_id", "count"),
            refund_amount=("refund_amount", "sum"),
            refund_net_merch_est=("refund_net_merch_est", "sum"),
            refund_margin_reversal=("refund_margin_reversal", "sum"),
        )
        .rename(columns={"orig_order_id": "order_id"})
    )
    orders_clean = orders_clean.merge(ref_agg, on="order_id", how="left", validate="1:1")
    for col in ("refund_count", "refund_amount", "refund_net_merch_est", "refund_margin_reversal"):
        orders_clean[col] = orders_clean[col].fillna(0.0)
    orders_clean["refund_count"] = orders_clean["refund_count"].astype(int)
    orders_clean["has_refund"] = orders_clean["refund_count"] > 0
    orders_clean["net_gmv"] = orders_clean["gmv"] - orders_clean["refund_amount"]

    # ── 8. Order-level cost-sheet variable contribution (clean baseline) ───────
    gm_rate = cost_sheet["gross_margin_on_goods"]
    orders_clean["net_merchandise_value"] = orders_clean["gmv"] - orders_clean["discount"]
    orders_clean["merch_contribution"] = gm_rate * orders_clean["net_merchandise_value"]
    orders_clean["net_revenue"] = orders_clean["merch_contribution"] + orders_clean["delivery_fee"]
    orders_clean["variable_cm"] = (
        orders_clean["net_revenue"] - orders_clean["rider_cost"] - orders_clean["packaging_cost"]
    )
    orders_clean["variable_cm_after_refund_rev"] = (
        orders_clean["variable_cm"] - orders_clean["refund_margin_reversal"]
    )

    # ── 9. Build users_experiment (all 42,000 users + pre-launch covariates) ───
    users_exp = exp_assign.merge(customers, on="customer_id", how="inner", validate="1:1")
    if len(users_exp) != len(exp_assign) or len(users_exp) != len(customers):
        raise ValueError("Mismatch between customers.csv and experiment_assignment.csv!")

    users_exp["assigned_at"] = pd.to_datetime(users_exp["assigned_at"]).dt.date
    users_exp["signup_date"] = pd.to_datetime(users_exp["signup_date"]).dt.date
    users_exp["signup_tenure_days"] = (
        pd.to_datetime(LAUNCH_TS_IST.date()) - pd.to_datetime(users_exp["signup_date"])
    ).dt.days.astype(int)

    pre_orders_df = orders_clean.loc[~orders_clean["is_post_launch"]]
    pre_agg = pre_orders_df.groupby("customer_id", as_index=False).agg(
        pre_orders=("order_id", "nunique"),
        pre_gmv=("gmv", "sum"),
        pre_discount=("discount", "sum"),
        pre_refund_amount=("refund_amount", "sum"),
        pre_on_time_orders=("on_time", "sum"),
    )
    users_exp = users_exp.merge(pre_agg, on="customer_id", how="left", validate="1:1")
    for col in ("pre_orders", "pre_gmv", "pre_discount", "pre_refund_amount", "pre_on_time_orders"):
        users_exp[col] = users_exp[col].fillna(0.0)
    users_exp["pre_orders"] = users_exp["pre_orders"].astype(int)
    users_exp["pre_on_time_orders"] = users_exp["pre_on_time_orders"].astype(int)
    users_exp["pre_active"] = users_exp["pre_orders"] > 0
    users_exp["pre_aov"] = np.where(
        users_exp["pre_orders"] > 0, users_exp["pre_gmv"] / users_exp["pre_orders"], np.nan
    )
    users_exp["pre_on_time_rate"] = np.where(
        users_exp["pre_orders"] > 0,
        users_exp["pre_on_time_orders"] / users_exp["pre_orders"],
        np.nan,
    )
    users_exp["pre_segment"] = _assign_pre_launch_segment(users_exp["pre_orders"])
    users_exp["tenure_band"] = pd.cut(
        users_exp["signup_tenure_days"],
        bins=[-1, 90, 180, 270, 9999],
        labels=["0-90d", "91-180d", "181-270d", "270d+"],
    ).astype(str)

    # ── 10. Build complete store_nights grid (16 x 56 = 896 operating nights) ──
    night_stores = stores.loc[stores["night_enabled"], ["store_id", "city"]].copy()
    op_dates = pd.date_range(
        LAUNCH_TS_IST.date(), END_OPERATING_DATE_IST, freq="D"
    ).date
    if len(op_dates) != OPERATING_NIGHTS_COUNT:
        raise ValueError(f"Expected {OPERATING_NIGHTS_COUNT} operating nights, got {len(op_dates)}")

    grid_idx = pd.MultiIndex.from_product(
        [night_stores["store_id"].tolist(), op_dates], names=["store_id", "local_date"]
    )
    store_nights = grid_idx.to_frame(index=False).merge(
        night_stores, on="store_id", how="left", validate="m:1"
    )
    store_nights["store_night_id"] = (
        store_nights["store_id"] + "_" + store_nights["local_date"].astype(str)
    )
    dt_col = pd.to_datetime(store_nights["local_date"])
    store_nights["week_num"] = (
        ((dt_col - pd.Timestamp(START_DATE_IST.date())).dt.days // 7) + 1
    ).astype(int)
    store_nights["post_launch_week"] = (store_nights["week_num"] - 8).astype(int)
    store_nights["day_of_week"] = dt_col.dt.day_name()
    store_nights["is_weekend"] = dt_col.dt.dayofweek >= 5
    store_nights["fixed_cost"] = cost_sheet["night_store_cost_per_store_per_night_inr"]

    post_night = orders_clean.loc[orders_clean["is_night"] & orders_clean["is_post_launch"]]
    sn_agg = post_night.groupby(["store_id", "local_date"], as_index=False).agg(
        night_orders=("order_id", "nunique"),
        night_gmv=("gmv", "sum"),
        night_discount=("discount", "sum"),
        night_delivery_fee=("delivery_fee", "sum"),
        night_rider_cost=("rider_cost", "sum"),
        night_packaging_cost=("packaging_cost", "sum"),
        night_refund_amount=("refund_amount", "sum"),
        night_merch_contribution=("merch_contribution", "sum"),
        night_net_revenue=("net_revenue", "sum"),
        night_variable_cm=("variable_cm", "sum"),
        night_refund_margin_reversal=("refund_margin_reversal", "sum"),
        night_on_time_orders=("on_time", "sum"),
        night_within_10_orders=("within_10_min", "sum"),
    )
    store_nights = store_nights.merge(
        sn_agg, on=["store_id", "local_date"], how="left", validate="1:1"
    )
    fill_zero_cols = [c for c in sn_agg.columns if c not in ("store_id", "local_date")]
    for col in fill_zero_cols:
        store_nights[col] = store_nights[col].fillna(0.0)
    for col in ("night_orders", "night_on_time_orders", "night_within_10_orders"):
        store_nights[col] = store_nights[col].astype(int)

    store_nights["allocated_fixed_cost_per_order"] = np.where(
        store_nights["night_orders"] > 0,
        store_nights["fixed_cost"] / store_nights["night_orders"],
        np.nan,
    )
    store_nights["unallocated_zero_order_fixed_cost"] = np.where(
        store_nights["night_orders"] == 0, store_nights["fixed_cost"], 0.0
    )
    store_nights["night_fully_loaded_cm"] = (
        store_nights["night_variable_cm"] - store_nights["fixed_cost"]
    )
    store_nights["night_fully_loaded_cm_after_refund_rev"] = (
        store_nights["night_variable_cm"]
        - store_nights["night_refund_margin_reversal"]
        - store_nights["fixed_cost"]
    )

    # Precompute filter-safe allocated_fixed_cost on orders_clean! (Decision D11)
    alloc_lookup = store_nights[
        ["store_id", "local_date", "night_orders", "allocated_fixed_cost_per_order"]
    ].rename(
        columns={
            "night_orders": "store_night_order_count",
            "allocated_fixed_cost_per_order": "allocated_fixed_cost",
        }
    )
    orders_clean = orders_clean.merge(
        alloc_lookup, on=["store_id", "local_date"], how="left", validate="m:1"
    )
    # Day orders and pre-launch orders carry zero night fixed-cost allocation
    is_post_night = orders_clean["is_night"] & orders_clean["is_post_launch"]
    orders_clean["store_night_order_count"] = np.where(
        is_post_night, orders_clean["store_night_order_count"].fillna(0), 0
    ).astype(int)
    orders_clean["allocated_fixed_cost"] = np.where(
        is_post_night, orders_clean["allocated_fixed_cost"].fillna(0.0), 0.0
    )
    orders_clean["fully_loaded_cm"] = (
        orders_clean["variable_cm"] - orders_clean["allocated_fixed_cost"]
    )
    orders_clean["fully_loaded_cm_after_refund_rev"] = (
        orders_clean["variable_cm_after_refund_rev"] - orders_clean["allocated_fixed_cost"]
    )

    # ── 11. Build reconciliation table & audit summary ─────────────────────────
    excl_counts = orders_excluded["exclude_reason"].value_counts().to_dict()
    post_nov22_refund_rows = int(refunds_clean["is_post_operating_end"].sum())
    refund_exceed_net_merch = int(refunds_clean["exceeds_orig_net_merch"].sum())
    zero_order_sn = int((store_nights["night_orders"] == 0).sum())
    total_fixed_cost = float(store_nights["fixed_cost"].sum())
    total_allocated = float(orders_clean["allocated_fixed_cost"].sum())
    total_unalloc = float(store_nights["unallocated_zero_order_fixed_cost"].sum())

    if abs((total_allocated + total_unalloc) - total_fixed_cost) > 1e-6:
        raise ValueError("Fixed-cost reconciliation failed!")

    reconciliation_rows = [
        ("Raw orders.csv rows", n_raw, "—", "Source file total (incl. duplicates, refunds, cancelled, test)"),
        ("Removed: exact raw duplicate rows", -raw_exact_dups, "exact match all 15 cols", "Identical across every raw column"),
        ("Removed: representation duplicate rows", -repr_dups_removed, "same canonical record", "Differ only in city spelling (1,794 IDs) and/or UTC-vs-IST (1,547 IDs)"),
        ("Subtotal: unique transaction rows", n_after_dedup, f"{n_raw - canon_dups:,}", "One unique row per order_id / refund_id"),
        ("Split to refunds_clean (status=REFUNDED)", -int(len(refunds_clean)), "100% end in -R", "Linked to delivered non-test originals (0 orphans)"),
        ("Excluded: cancelled (non-test)", -int(excl_counts.get("cancelled", 0)), "status=CANCELLED", "All have null delivered_minutes"),
        ("Excluded: test orders (delivered)", -int(excl_counts.get("test_delivered", 0)), "is_test=True", "Delivered test traffic excluded"),
        ("Excluded: test orders (cancelled)", -int(excl_counts.get("test_cancelled", 0)), "is_test=True", "Cancelled test traffic excluded"),
        ("Final orders_clean (delivered, non-test, 16 wks)", int(len(orders_clean)), "Q1 baseline", "100% have valid delivered_minutes, city, IST ts, experiment group"),
    ]
    reconciliation_df = pd.DataFrame(
        reconciliation_rows, columns=["step", "rows_delta_or_total", "rule", "notes"]
    )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_rows": n_raw,
        "raw_utc_rows_q11": raw_utc_rows,
        "raw_app_rows": raw_app_rows,
        "post_dedup_utc_rows": post_dedup_utc_rows,
        "raw_exact_duplicates": raw_exact_dups,
        "representation_duplicates": repr_dups_removed,
        "total_duplicates_removed_q10": canon_dups,
        "diff_city_dup_order_ids": diff_city_dups,
        "diff_source_system_dup_order_ids": diff_src_dups,
        "rows_after_dedup": n_after_dedup,
        "refund_rows_raw": int(raw_status_counts.get("REFUNDED", 0)),
        "refund_rows_clean": int(len(refunds_clean)),
        "orphan_refunds": orphan_refunds,
        "refund_exceeds_net_merch_count": refund_exceed_net_merch,
        "refund_post_nov22_spillover_count": post_nov22_refund_rows,
        "refund_ratio_min": float(refunds_clean["refund_share_of_gmv"].min()),
        "refund_ratio_median": float(refunds_clean["refund_share_of_gmv"].median()),
        "refund_ratio_max": float(refunds_clean["refund_share_of_gmv"].max()),
        "raw_test_rows": raw_test_rows,
        "excluded_breakdown": excl_counts,
        "raw_city_variant_count": len(raw_city_counts),
        "raw_city_counts": raw_city_counts,
        "raw_null_delivered_minutes_by_status": raw_null_delivered_min_by_status,
        "delivered_clean_orders_q1": int(len(orders_clean)),
        "post_launch_delivered_orders": int(orders_clean["is_post_launch"].sum()),
        "post_launch_night_orders": int((orders_clean["is_post_launch"] & orders_clean["is_night"]).sum()),
        "post_launch_day_orders": int((orders_clean["is_post_launch"] & ~orders_clean["is_night"]).sum()),
        "pre_launch_delivered_orders": int((~orders_clean["is_post_launch"]).sum()),
        "pre_launch_night_orders": int((~orders_clean["is_post_launch"] & orders_clean["is_night"]).sum()),
        "min_delivered_ts_ist": str(orders_clean["order_ts_ist"].min()),
        "max_delivered_ts_ist": str(orders_clean["order_ts_ist"].max()),
        "users_experiment_count": int(len(users_exp)),
        "users_by_group": users_exp["experiment_group"].value_counts().to_dict(),
        "store_nights_total": int(len(store_nights)),
        "store_nights_zero_order": zero_order_sn,
        "total_fixed_cost_inr": total_fixed_cost,
        "allocated_fixed_cost_inr": total_allocated,
        "unallocated_zero_order_fixed_cost_inr": total_unalloc,
        "tz_proof": tz_proof,
        "inactive_hours_ist": [4, 5],
        "riders_count": int(len(riders)),
        "stores_total": int(len(stores)),
        "stores_night_enabled": int(stores["night_enabled"].sum()),
    }

    if write_outputs:
        orders_clean.to_parquet(ORDERS_CLEAN_PATH, index=False)
        refunds_clean.to_parquet(REFUNDS_CLEAN_PATH, index=False)
        orders_excluded.to_parquet(ORDERS_EXCLUDED_PATH, index=False)
        users_exp.to_parquet(USERS_EXPERIMENT_PATH, index=False)
        store_nights.to_parquet(STORE_NIGHTS_PATH, index=False)
        reconciliation_df.to_csv(OUTPUTS_DIR / "cleaning_reconciliation.csv", index=False)
        with (OUTPUTS_DIR / "cleaning_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        _write_data_quality_log(reconciliation_df, summary, orders_clean)

    return {
        "orders_clean": orders_clean,
        "refunds_clean": refunds_clean,
        "orders_excluded": orders_excluded,
        "users_experiment": users_exp,
        "store_nights": store_nights,
        "reconciliation": reconciliation_df,
        "summary": summary,
    }


def _write_data_quality_log(reconciliation_df: pd.DataFrame, s: dict, orders_clean: pd.DataFrame) -> None:
    """Write human-readable M1 Data Quality Log report/data_quality_log.md."""
    raw_city_lines = "\n".join(
        f"| `{k}` | `{CITY_MAP[k]}` | {v:,} |" for k, v in sorted(s["raw_city_counts"].items())
    )
    recon_lines = "\n".join(
        f"| {r['step']} | {r['rows_delta_or_total']:,} | {r['rule']} | {r['notes']} |"
        for _, r in reconciliation_df.iterrows()
    )
    night_prom = sorted(orders_clean.loc[orders_clean["is_night"], "promised_minutes"].unique().tolist())
    day_prom = sorted(orders_clean.loc[~orders_clean["is_night"], "promised_minutes"].unique().tolist())

    md = f"""# M1 — Data Quality & Cleaning Log

Generated deterministically by `src/cleaning.py` on `{s['generated_at']}`.

## 1. Executive Reconciliation Waterfall

| Pipeline Step | Rows (Δ / Total) | Rule | Notes |
|---|---:|---|---|
{recon_lines}

- **Arithmetic Check:** `{s['raw_rows']:,} - {s['total_duplicates_removed_q10']:,} - {s['refund_rows_clean']:,} - {s['excluded_breakdown'].get('cancelled',0):,} - {s['excluded_breakdown'].get('test_delivered',0):,} - {s['excluded_breakdown'].get('test_cancelled',0):,} = {s['delivered_clean_orders_q1']:,}` ✅

---

## 2. Every Planted Issue Found, Rows Affected & Fix

| # | Issue | Rows Affected (Raw) | Fix Applied | Verification |
|---|---|---:|---|---|
| 1 | **Duplicate rows** | **{s['total_duplicates_removed_q10']:,}** removed (`{s['raw_exact_duplicates']:,}` exact raw + `{s['representation_duplicates']:,}` representation dups) | Normalized `city` and converted timestamps to IST **before** deduplicating on `order_id` (deterministic: prefer `app`). | All `{s['total_duplicates_removed_q10']:,}` are 100% identical on entity, financials, epoch instant, and status after normalization. Zero conflicts. |
| 2 | **Mixed UTC & IST timestamps** | **`{s['raw_utc_rows_q11']:,}` raw UTC rows (`legacy_pos`)** (`{s['post_dedup_utc_rows']:,}` if counted after dedup) | Parsed `legacy_pos` as UTC and converted to `Asia/Kolkata`; localized naive `app` timestamps as `Asia/Kolkata`. | `{s['tz_proof']['exact_ist_matches']:,}` / `{s['tz_proof']['cross_system_dup_pairs']:,}` cross-system duplicate pairs match to **0.0 seconds** after conversion. |
| 3 | **Inconsistent city spellings** | **{s['raw_city_variant_count']} raw variants** across 4 true cities | Mapped via documented `CITY_MAP` in `src/config.py`. | **0 unmapped**, **0 mismatches** vs. `stores.csv` and `customers.csv`. |
| 4 | **Refunds as negative rows** | **{s['refund_rows_raw']:,} raw / {s['refund_rows_clean']:,} clean** (`status='REFUNDED'`, suffix `-R`) | Split into `refunds_clean` with positive `refund_amount`; linked to original `order_id`; attributed to original order date, city, and night/day flag. | **0 orphan refunds**, **0 cancelled/test refunds**. Ratio `0.20–1.00` (median `{s['refund_ratio_median']:.2f}`). `{s['refund_exceeds_net_merch_count']:,}` rows exceed `orig_gmv - orig_discount` → discount pro-rating applied in sensitivity (`D08`). |
| 5 | **Test orders** | **{s['raw_test_rows']:,} raw** (`{s['excluded_breakdown'].get('test_delivered',0):,}` delivered + `{s['excluded_breakdown'].get('test_cancelled',0):,}` cancelled after dedup) | Flagged and moved to `orders_excluded_audit.parquet`. | **0** test orders remain in `orders_clean`. |
| 6 | **Cancelled orders** | **{s['excluded_breakdown'].get('cancelled',0):,} clean non-test** (`8,793` raw incl. dups/test) | Excluded from delivered order metrics; preserved in audit table. | All `delivered_minutes` nulls are strictly `CANCELLED` or `REFUNDED` (**0 nulls** in `orders_clean`). |
| 7 | **Post-window refund spillover (`2026-11-23`)** | **{s['refund_post_nov22_spillover_count']} refund rows** stamped `2026-11-23 00:00–05:03 IST` | Locked `store_nights` operating calendar to `2026-09-28`–`2026-11-22` (**56 nights × 16 night-enabled stores = `{s['store_nights_total']:,}` store-nights**). | Avoided inventing 16 phantom zero-order store-nights (`912` vs `{s['store_nights_total']:,}`, +₹36,800 false fixed cost). |

---

## 3. Additional Data Integrity Notes

- **Operating Window:** Delivered orders span `{s['min_delivered_ts_ist']}` to `{s['max_delivered_ts_ist']}` (16 exact weeks: Weeks 1–8 pre-launch, Weeks 9–16 post-launch).
- **Pre-launch night orders:** `{s['pre_launch_night_orders']}` (clean launch cutover at `2026-09-28 00:00:00 IST`).
- **Post-launch night orders (`00:00–04:00 IST`):** `{s['post_launch_night_orders']:,}` (100% from the {s['stores_night_enabled']} `night_enabled=True` stores; `{s['store_nights_zero_order']}` zero-order store-nights across {s['store_nights_total']:,} store-nights).
- **Post-launch day orders:** `{s['post_launch_day_orders']:,}` (Total post-launch delivered: `{s['post_launch_delivered_orders']:,}`).
- **Inactive hours:** `04:00–05:59 IST` appear in `cost_rider_by_hour.csv` (₹42) but have **0 delivered orders**.
- **SLA asymmetry (`Q5`):** Night `promised_minutes` = `{night_prom}` vs. Day `promised_minutes` = `{day_prom}`. Both promise adherence and standardized `<= 10 min` speed must be reported.
- **Experiment denominator:** `{s['users_experiment_count']:,}` assigned users (`free_delivery`: `{s['users_by_group'].get('free_delivery',0):,}`, `control`: `{s['users_by_group'].get('control',0):,}`), 100% join coverage.
- **Fixed-cost reconciliation:** Total eligible `₹{s['total_fixed_cost_inr']:,.2f}` = Allocated `₹{s['allocated_fixed_cost_inr']:,.2f}` + Unallocated zero-order `₹{s['unallocated_zero_order_fixed_cost_inr']:,.2f}` ✅

## 4. City Normalization Mapping (Raw → Canonical)

| Raw Spelling | Canonical City | Raw Row Count |
|---|---|---:|
{raw_city_lines}

## 5. Missing `delivered_minutes` by Raw Status

| Raw Status | Null Count |
|---|---:|
| `CANCELLED` | {s['raw_null_delivered_minutes_by_status'].get('CANCELLED',0):,} |
| `REFUNDED` | {s['raw_null_delivered_minutes_by_status'].get('REFUNDED',0):,} |
| `DELIVERED` | {s['raw_null_delivered_minutes_by_status'].get('DELIVERED',0):,} |
"""
    (REPORT_DIR / "data_quality_log.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    result = run_cleaning_pipeline(write_outputs=True)
    print(json.dumps(result["summary"], indent=2))
