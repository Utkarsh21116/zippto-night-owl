# M3 — The 12 Business Questions & Answer Table

All answers computed strictly on canonical cleaned data (`src/cleaning.py`) and cross-verified by two independent Pandas implementations in `tests/test_metrics.py`.

| Q | Question | Answer | Unit | Scope | Numerator / Denominator | Executed Pandas Query | Notes |
|---|---|---|---|---|---|---|---|
| **Q1** | Delivered orders after cleaning (all 16 weeks) | **316,981** | orders | 2026-08-03 to 2026-11-22 IST (all 16 weeks) | 316,981 unique delivered non-test orders | `orders["order_id"].nunique()` | Excludes 3,702 dups, 10,005 refunds, 8,661 cancelled, 900 test orders. |
| **Q2** | Net GMV (GMV minus refunds) by city since launch, ranked | **#1 Bengaluru: ₹32,123,771.74 | #2 Mumbai: ₹29,164,027.49 | #3 Gurugram: ₹17,017,372.66 | #4 Hyderabad: ₹16,815,852.52** | INR | Since launch (>= 2026-09-28 00:00 IST) | sum(gmv - linked_refund_amount) by original order city | `post.groupby("city")["net_gmv"].sum().sort_values(ascending=False)` | Total post-launch net GMV: ₹95,121,024.41. Refunds attributed to original order date & city. |
| **Q3** | Share of orders since launch that are night orders (%) | **16.89%** | % | Since launch (>= 2026-09-28 00:00 IST) | 29,343 / 173,726 | `post["is_night"].mean() * 100` | Night = 00:00 <= IST < 04:00. Pre-launch had 0 night orders. |
| **Q4** | Average order value (GMV) of night and day orders since launch | **Night: ₹475.08 | Day: ₹575.30** | INR/order | Since launch (>= 2026-09-28 00:00 IST) | Night: ₹13,940,154.26 / 29,343 | Day: ₹83,063,651.18 / 144,383 | `post.groupby("is_night").apply(lambda g: g["gmv"].sum() / len(g))` | Gross GMV per delivered order (pre-discount, pre-refund). |
| **Q5** | On-time % (delivered <= promised min) for night & day since launch | **Night: 80.31% | Day: 66.58%** | % | Since launch (>= 2026-09-28 00:00 IST) | Night: 23,566/29,343 | Day: 96,136/144,383 | `post.groupby("is_night")["on_time"].mean() * 100` | SLA asymmetry: Night promised 15 min vs Day 10 min. Standardized <=10 min speed: Night 28.35% vs Day 66.58%. Missing durations: 0. |
| **Q6** | Contribution margin per order (night & day) since launch | **Night: ₹-21.52 (var: ₹48.71) | Day: ₹97.17** | INR/order | Since launch (>= 2026-09-28 00:00 IST) | Night: (₹1,429,286.57 - ₹2,060,800.00) / 29,343 | Day: ₹14,030,313.76 / 144,383 | `(post_night["variable_cm"].sum() - store_nights["fixed_cost"].sum()) / len(post_night)` | Exact cost_sheet.json formula (incl. all 896 store-nights = ₹2,060,800). With 22% refund-margin reversal sensitivity: Night ₹-24.30, Day ₹94.93. No day fixed store cost in cost sheet. |
| **Q7** | City with most negative contribution margin per night order | **Hyderabad (₹-52.14/order)** | INR/order | Since launch, night orders (00:00-04:00 IST) | Hyderabad: ₹-52.14 (n=5,061) | Gurugram: ₹-50.65 (n=5,239) | Mumbai: ₹-9.41 (n=8,973) | Bengaluru: ₹-1.77 (n=10,070) | `q7_df.sort_values("cm_per_night_order").iloc[0]` | Includes full ₹2,300/store-night across 224 store-nights per city. Worst total loss may differ from worst per-order loss (see M2). |
| **Q8** | Night repeat rate (% with >=2 night orders since launch) | **85.72%** | % | Since launch, customers with >=1 night order | 7,687 / 8,968 | `c = post_night.groupby("customer_id")["order_id"].nunique(); (c >= 2).mean() * 100` | Denominator is unique night customers, NOT all 42,000 registered users. |
| **Q9** | Refund rate (refunded GMV as % of GMV) for night & day since launch | **Night: 2.72% | Day: 1.81%** | % | Since launch (>= 2026-09-28 00:00 IST) | Night: ₹378,998.28 / ₹13,940,154.26 | Day: ₹1,503,782.75 / ₹83,063,651.18 | `post.groupby("is_night").apply(lambda g: g["refund_amount"].sum() / g["gmv"].sum() * 100)` | Refunded-order count rate: Night 4.62% vs Day 2.99%. Original order attribution used. |
| **Q10** | Duplicate order rows removed | **3,702** | rows | Raw orders.csv (340,249 rows) | 1,133 exact raw + 2,569 representation dups | `raw_orders.duplicated(subset=["order_id"]).sum()` | After city & IST normalization, all 3,702 duplicate rows are exact canonical matches (0 conflicting records). |
| **Q11** | Raw rows with timestamps stamped in UTC | **102,224** | rows | Raw orders.csv (before deduplication) | 102,224 / 340,249 raw rows | `(raw_orders["source_system"] == "legacy_pos").sum()` | Counted BEFORE dedup as requested (post-dedup legacy_pos = 100,367). 100% end in 'Z' and match app IST to 0.0s. |
| **Q12** | Experiment: night orders per assigned user (free vs control) & % lift | **Free: 0.7467 | Control: 0.6501 | Lift: +14.85%** | orders/user (% lift) | Since launch, all 42,000 assigned users (ITT) | Free: 15,754/21,098 | Control: 13,589/20,902 | `users.merge(user_night, on="customer_id", how="left").fillna(0).groupby("experiment_group")["night_orders"].mean()` | Includes zero-order assigned users. See M4 for 95% stratified bootstrap CI, p-value, and weekly novelty test. |

## Q2 Detail — Net GMV by City (Since Launch, Ranked)

| Rank | City | Orders | Gross GMV (₹) | Refunds (₹) | Net GMV (₹) |
|---:|---|---:|---:|---:|---:|
| 1 | Bengaluru | 58,749 | 32,768,928.70 | 645,156.96 | **32,123,771.74** |
| 2 | Mumbai | 53,326 | 29,750,190.00 | 586,162.51 | **29,164,027.49** |
| 3 | Gurugram | 31,009 | 17,351,666.92 | 334,294.26 | **17,017,372.66** |
| 4 | Hyderabad | 30,642 | 17,133,019.82 | 317,167.30 | **16,815,852.52** |

## Q7 Detail — Night Contribution Margin by City (Since Launch)

| City | Night Orders | Store-Nights | Fixed Cost (₹) | Variable CM (₹) | Fully Loaded CM (₹) | CM/Order (₹) | CM/Order w/ Refund Rev. (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hyderabad | 5,061 | 224 | 515,200.00 | 251,303.83 | -263,896.17 | **-52.14** | -54.62 |
| Gurugram | 5,239 | 224 | 515,200.00 | 249,820.05 | -265,379.95 | **-50.65** | -53.43 |
| Mumbai | 8,973 | 224 | 515,200.00 | 430,778.42 | -84,421.58 | **-9.41** | -12.27 |
| Bengaluru | 10,070 | 224 | 515,200.00 | 497,384.28 | -17,815.72 | **-1.77** | -4.63 |
