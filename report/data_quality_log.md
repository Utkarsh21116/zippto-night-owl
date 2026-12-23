# M1 — Data Quality & Cleaning Log

Generated deterministically by `src/cleaning.py` on `2026-12-24T00:43:14`.

## 1. Executive Reconciliation Waterfall

| Pipeline Step | Rows (Δ / Total) | Rule | Notes |
|---|---:|---|---|
| Raw orders.csv rows | 340,249 | — | Source file total (incl. duplicates, refunds, cancelled, test) |
| Removed: exact raw duplicate rows | -1,133 | exact match all 15 cols | Identical across every raw column |
| Removed: representation duplicate rows | -2,569 | same canonical record | Differ only in city spelling (1,794 IDs) and/or UTC-vs-IST (1,547 IDs) |
| Subtotal: unique transaction rows | 336,547 | 336,547 | One unique row per order_id / refund_id |
| Split to refunds_clean (status=REFUNDED) | -10,005 | 100% end in -R | Linked to delivered non-test originals (0 orphans) |
| Excluded: cancelled (non-test) | -8,661 | status=CANCELLED | All have null delivered_minutes |
| Excluded: test orders (delivered) | -870 | is_test=True | Delivered test traffic excluded |
| Excluded: test orders (cancelled) | -30 | is_test=True | Cancelled test traffic excluded |
| Final orders_clean (delivered, non-test, 16 wks) | 316,981 | Q1 baseline | 100% have valid delivered_minutes, city, IST ts, experiment group |

- **Arithmetic Check:** `340,249 - 3,702 - 10,005 - 8,661 - 870 - 30 = 316,981` ✅

---

## 2. Every Planted Issue Found, Rows Affected & Fix

| # | Issue | Rows Affected (Raw) | Fix Applied | Verification |
|---|---|---:|---|---|
| 1 | **Duplicate rows** | **3,702** removed (`1,133` exact raw + `2,569` representation dups) | Normalized `city` and converted timestamps to IST **before** deduplicating on `order_id` (deterministic: prefer `app`). | All `3,702` are 100% identical on entity, financials, epoch instant, and status after normalization. Zero conflicts. |
| 2 | **Mixed UTC & IST timestamps** | **`102,224` raw UTC rows (`legacy_pos`)** (`100,367` if counted after dedup) | Parsed `legacy_pos` as UTC and converted to `Asia/Kolkata`; localized naive `app` timestamps as `Asia/Kolkata`. | `1,547` / `1,547` cross-system duplicate pairs match to **0.0 seconds** after conversion. |
| 3 | **Inconsistent city spellings** | **13 raw variants** across 4 true cities | Mapped via documented `CITY_MAP` in `src/config.py`. | **0 unmapped**, **0 mismatches** vs. `stores.csv` and `customers.csv`. |
| 4 | **Refunds as negative rows** | **10,128 raw / 10,005 clean** (`status='REFUNDED'`, suffix `-R`) | Split into `refunds_clean` with positive `refund_amount`; linked to original `order_id`; attributed to original order date, city, and night/day flag. | **0 orphan refunds**, **0 cancelled/test refunds**. Ratio `0.20–1.00` (median `0.60`). `275` rows exceed `orig_gmv - orig_discount` → discount pro-rating applied in sensitivity (`D08`). |
| 5 | **Test orders** | **917 raw** (`870` delivered + `30` cancelled after dedup) | Flagged and moved to `orders_excluded_audit.parquet`. | **0** test orders remain in `orders_clean`. |
| 6 | **Cancelled orders** | **8,661 clean non-test** (`8,793` raw incl. dups/test) | Excluded from delivered order metrics; preserved in audit table. | All `delivered_minutes` nulls are strictly `CANCELLED` or `REFUNDED` (**0 nulls** in `orders_clean`). |
| 7 | **Post-window refund spillover (`2026-11-23`)** | **36 refund rows** stamped `2026-11-23 00:00–05:03 IST` | Locked `store_nights` operating calendar to `2026-09-28`–`2026-11-22` (**56 nights × 16 night-enabled stores = `896` store-nights**). | Avoided inventing 16 phantom zero-order store-nights (`912` vs `896`, +₹36,800 false fixed cost). |

---

## 3. Additional Data Integrity Notes

- **Operating Window:** Delivered orders span `2026-08-03 06:00:31+05:30` to `2026-11-22 23:59:33+05:30` (16 exact weeks: Weeks 1–8 pre-launch, Weeks 9–16 post-launch).
- **Pre-launch night orders:** `0` (clean launch cutover at `2026-09-28 00:00:00 IST`).
- **Post-launch night orders (`00:00–04:00 IST`):** `29,343` (100% from the 16 `night_enabled=True` stores; `0` zero-order store-nights across 896 store-nights).
- **Post-launch day orders:** `144,383` (Total post-launch delivered: `173,726`).
- **Inactive hours:** `04:00–05:59 IST` appear in `cost_rider_by_hour.csv` (₹42) but have **0 delivered orders**.
- **SLA asymmetry (`Q5`):** Night `promised_minutes` = `[15]` vs. Day `promised_minutes` = `[10]`. Both promise adherence and standardized `<= 10 min` speed must be reported.
- **Experiment denominator:** `42,000` assigned users (`free_delivery`: `21,098`, `control`: `20,902`), 100% join coverage.
- **Fixed-cost reconciliation:** Total eligible `₹2,060,800.00` = Allocated `₹2,060,800.00` + Unallocated zero-order `₹0.00` ✅

## 4. City Normalization Mapping (Raw → Canonical)

| Raw Spelling | Canonical City | Raw Row Count |
|---|---|---:|
| `BLR` | `Bengaluru` | 11,501 |
| `Bangalore` | `Bengaluru` | 11,578 |
| `Bengaluru` | `Bengaluru` | 80,300 |
| `Bombay` | `Mumbai` | 15,687 |
| `Gurgaon` | `Gurugram` | 9,228 |
| `Gurugram` | `Gurugram` | 42,640 |
| `Hyd` | `Hyderabad` | 9,035 |
| `Hyderabad` | `Hyderabad` | 42,111 |
| `Mumbai` | `Mumbai` | 72,839 |
| `bengaluru ` | `Bengaluru` | 11,624 |
| `gurugram` | `Gurugram` | 9,088 |
| `hyderabad ` | `Hyderabad` | 9,041 |
| `mumbai` | `Mumbai` | 15,577 |

## 5. Missing `delivered_minutes` by Raw Status

| Raw Status | Null Count |
|---|---:|
| `CANCELLED` | 8,793 |
| `REFUNDED` | 10,128 |
| `DELIVERED` | 0 |
