# Data Dictionary — Zippto Night Owl (v1.1)

All source files live untouched in `Data/`. Cryptographic SHA-256 checksums recorded prior to building any pipeline code.

## 1. Raw Source Inventory & Checksums

| File | Bytes | Rows | Grain | SHA-256 |
|---|---:|---:|---|---|
| `orders.csv` | 36,922,116 | 340,249 | Raw order/refund transaction row (contains duplicates, test orders, UTC+IST mixed) | `EDC4F4FE34450A0651FDC2E34A60A2ACA5D440C7DE36E5461391F58B191B643A` |
| `customers.csv` | 1,172,579 | 42,000 | One row per customer | `27F8A912C85715843D158BA13D9FD1BFF4F69C5DE262E88B216A5DA3DA02323A` |
| `experiment_assignment.csv` | 1,260,629 | 42,000 | One row per assigned eligible customer | `93F293DE82D980D78F0D2A9793A25604DB3C3939819BA5575467C3433E50A721` |
| `stores.csv` | 628 | 28 | One row per dark store | `1CB786716E2D85A68EEFA7F1B2AF90DF827F821B33F6DBE6423703759534ADFC` |
| `riders.csv` | 4,094 | 240 | One row per rider | `08F1467AD0AE74EBE0B993A83B5646BADDE1343A4DBF73BBF1AF531F36F2BFA9` |
| `cost_sheet.json` | 324 | — | Cost parameters (22% gross margin, ₹7 packaging, ₹2,300/store-night) | `FC6EDD8559A59E517C8D1DB386A632F9E3E6B2519B9C3C671A541EBE90A920E7` |
| `cost_rider_by_hour.csv` | 208 | 24 | One row per IST hour (`0`–`23`) | `4F8BA6517B8B0EE5B9C973FD2251528237CC6DE68F49CCD79A35F2B010EC9340` |
| `questions.md` | 1,811 | — | Official 12 business questions & definitions | `182127572EDA790DA460D73F006DECD3D777F2BFA7633BF92853FA56C13BB916` |
| `README.md` | 810 | — | Dataset README (v1.1) | `A26302AF0458A483B89F3DCFD8D970ADB097DE0D5F43F3168236EC2BAE2C2107` |

**Note on privacy:** Customer IDs (`C000000`–`C041999`), store IDs, and rider IDs are entirely synthetic pseudonymous keys. There are no names, phone numbers, addresses, emails, or payment credentials in any source file.

---

## 2. Raw Schema Details

### `orders.csv` (340,249 rows × 15 cols)
- `order_id` (str): Primary key candidate; refunds carry `-R` suffix linked to base `order_id`. Contains 3,702 duplicate IDs prior to cleaning.
- `customer_id` (str): FK → `customers.customer_id` / `experiment_assignment.customer_id`. Zero nulls.
- `store_id` (str): FK → `stores.store_id`. Zero nulls.
- `rider_id` (str): FK → `riders.rider_id`. Zero nulls.
- `city` (str): 13 raw variants (`BLR`, `Bangalore`, `Bengaluru`, `bengaluru `, `Bombay`, `Mumbai`, `mumbai`, `Gurgaon`, `Gurugram`, `gurugram`, `Hyd`, `Hyderabad`, `hyderabad `).
- `created_at` (str): Timestamp string; format depends on `source_system`.
- `source_system` (str): `app` (238,025 rows, naive local **IST**) or `legacy_pos` (102,224 rows, ISO-8601 `...T...Z` **UTC**). Cross-checked via 1,547 duplicate `order_id` pairs where `legacy_pos` is exactly 5h 30m behind `app`.
- `status` (str): `DELIVERED` (321,328), `REFUNDED` (10,128), `CANCELLED` (8,793).
- `gmv` (float, INR): Gross merchandise value. Positive for `DELIVERED`/`CANCELLED`, negative for `REFUNDED`.
- `discount` (float, INR): Promo discount applied (positive amount, `0` on `REFUNDED` rows).
- `delivery_fee` (float, INR): Actual fee collected (`15.0` day, `25.0` night control, `0.0` night `free_delivery` and `REFUNDED`).
- `promo_code` (str, nullable): `SAVE15` (day only, 53,726 raw), `NIGHT15` (night only, 5,624 raw), or null (280,899 raw).
- `promised_minutes` (int): `10` (100% of day orders), `15` (100% of night orders).
- `delivered_minutes` (float, nullable): Actual delivery time in minutes. Null *only* for `CANCELLED` (8,793) and `REFUNDED` (10,128); 0 nulls among `DELIVERED`.
- `is_test` (bool): `True` (917 raw: 886 delivered, 31 cancelled, 0 refunded), `False` (339,332).

### `customers.csv` (42,000 rows × 3 cols)
- `customer_id` (PK), `city` (4 canonical cities), `signup_date` (`2025-06-30` to `2026-08-03`).

### `experiment_assignment.csv` (42,000 rows × 3 cols)
- `customer_id` (PK, exact 1:1 match with `customers.csv`), `experiment_group` (`free_delivery`: 21,098; `control`: 20,902), `assigned_at` (`2026-09-28` for all 42,000 rows).

### `stores.csv` (28 rows × 3 cols)
- `store_id` (PK), `city` (7 stores per city), `night_enabled` (`True`: 4 per city = 16 total; `False`: 3 per city = 12 total).

### `riders.csv` (240 rows × 2 cols)
- `rider_id` (PK), `city` (60 riders per city).

### `cost_sheet.json` & `cost_rider_by_hour.csv`
- `gross_margin_on_goods`: `0.22` (22% of `GMV - discount`).
- `packaging_cost_per_order`: `7.0` INR per delivered order.
- `night_store_cost_per_store_per_night_inr`: `2300.0` INR per night-enabled store per operating night (`00:00`–`04:00` IST) since launch (`2026-09-28` through `2026-11-22`).
- `rider_cost_per_order`: `58.0` INR (hours `00`–`03`), `42.0` INR (hours `04`–`05`, `22`–`23`), `34.0` INR (hours `06`–`21`). Note: 0 orders occur in hours `04`–`05`.

---

## 3. Canonical Processed Tables (`data/processed/`)

| Table | Grain | Key | Purpose |
|---|---|---|---|
| `orders_clean.parquet` | One row per valid delivered, non-test original order (16 weeks) | `order_id` | Core order table for Q1–Q9, dashboards, and economics |
| `refunds_clean.parquet` | One row per deduplicated refund transaction | `refund_id` | Positive `refund_amount` linked to `orig_order_id`, attributed to original order date/city/night flag |
| `orders_excluded_audit.parquet` | One row per deduplicated cancelled or test order | `order_id` | Full auditability of excluded non-refund rows |
| `users_experiment.parquet` | One row per assigned eligible customer (all 42,000, incl. zero-order users) | `customer_id` | ITT experiment denominator, assignment, city, signup tenure, pre-launch covariates |
| `store_nights.parquet` | One row per night-enabled store × post-launch operating night (`16 × 56 = 896`) | `store_night_id` | Complete fixed-cost universe (₹2,300/row), full order count & precomputed per-order allocation |
| `order_economics.parquet` | One row per delivered, non-test order (with cost & refund join) | `order_id` | Order-level revenue bridge, variable CM, refund-margin sensitivity, filter-safe allocated fixed cost |

## 4. Key Canonical Derived Fields

- `order_ts_ist`: Timezone-aware timestamp in `Asia/Kolkata`.
- `local_date`: IST calendar date (`datetime.date`).
- `local_hour`: IST hour integer `0`–`23`.
- `is_night`: `True` iff `local_hour in {0, 1, 2, 3}` (`00:00 <= local time < 04:00 IST`).
- `hour_band`: `Night (00-04)`, `Morning (06-12)`, `Afternoon (12-17)`, `Evening (17-22)`, `Late Eve (22-24)`.
- `is_post_launch`: `True` iff `order_ts_ist >= 2026-09-28 00:00:00+05:30`.
- `week_num`: 1-based week index from `2026-08-03` (`1`–`8` pre-launch; `9`–`16` post-launch); `post_launch_week` = `1`–`8`.
- `on_time`: `delivered_minutes <= promised_minutes` (valid for all delivered orders).
- `within_10_min`: `delivered_minutes <= 10` (standardized speed metric neutralizing 15 vs 10 min SLA).
- `net_merchandise_value`: `gmv - discount`.
- `merch_contribution`: `0.22 * (gmv - discount)`.
- `variable_cm`: `0.22 * (gmv - discount) + delivery_fee - rider_cost - packaging_cost`.
- `refund_net_merch_est`: Discount-pro-rated refunded net merchandise (`refund_amount * (orig_gmv - orig_discount) / orig_gmv`).
- `refund_margin_reversal`: `0.22 * refund_net_merch_est` (sensitivity adjustment, never double-counted with baseline!).
- `allocated_fixed_cost`: `2300 / store_night_order_count` computed on the **complete** store-night before any filtering (`0` for day orders).
