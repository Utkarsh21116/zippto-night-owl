# 3–5 Minute Judge Walkthrough Script & Q&A Prep

## Opening Hook (30 sec)
> "Zippto asked whether Night Owl works and whether free delivery should continue. We kept **Decision A (night operations)** and **Decision B (free-delivery waiver)** strictly separate — and verified every number with **26 automated tests** across a pure Python/Pandas pipeline. Bottom line: **keep night ops only in Bengaluru under paid ₹25 delivery, sprint Mumbai, sunset Gurugram/Hyderabad if fixed costs are avoidable, and end the free-delivery waiver immediately.**"

---

## Walkthrough Q1 — "Walk us through a cleaning decision." (60–75 sec)
Pick **the two sharpest real discoveries** (they'll be floored!):
1. **Duplicates (`Q10`: `3,702`) + Timezone proof (`Q11`: `102,224` raw UTC):**
   - "A naive `df.duplicated()` only catches **1,133 exact row duplicates**, missing **2,569 representation duplicates** that share the same `order_id`, customer, financials, and epoch instant — differing *only* in city spelling (1,794 IDs, e.g., `Mumbai` vs `mumbai `) and/or `legacy_pos` UTC vs `app` IST (1,547 IDs).
   - After normalizing city and converting `legacy_pos` UTC → `Asia/Kolkata`, **all 1,547 cross-system duplicate pairs match to 0.0 seconds** — proving our timezone rule mathematically — and all 3,702 duplicates become exact canonical matches.
   - And for `Q11`, we counted `legacy_pos` **before** deduplication (`102,224` raw rows vs `100,367` post-dedup)."
2. **The `2026-11-23` spillover trap (`896` vs `912` store-nights):**
   - "36 rows fall on `2026-11-23` (00:00–05:03 IST), and **every single one is a `REFUNDED` row** linked to `2026-11-22` evening orders. Using raw `max(date)` would invent 16 fake zero-order nights (+₹36,800 phantom fixed cost). We locked the calendar to the **56 operating nights** (`2026-09-28`–`2026-11-22` × 16 night-enabled stores = **896 store-nights**, 0 zero-order nights, `₹20,60,800` exact)."

---

## Walkthrough Q2 — "How did you compute contribution margin?" (60–75 sec)
- "We follow `cost_sheet.json` verbatim for the official **Q6** baseline:
  `Net revenue = 22% × (GMV − discount) + collected delivery fee`
  minus rider cost (`₹58` night, `₹34–42` day) and packaging (`₹7`).
- That gives **+₹48.71/order variable CM** at night (vs **+₹97.17** day — noting the cost sheet has **no day fixed store cost**).
- Subtracting the **₹2,300/store-night** fixed cost (`₹20,60,800 ÷ 29,343 = ₹70.23/order`) flips Q6 baseline to **−₹21.52/order**.
- **Two extra pieces of financial rigor:**
  1. **22% refund-margin reversal sensitivity (`−₹2.78/order` → `−₹24.30/order`):** We do *not* subtract 100% of refunded GMV as a principal loss (we show that only as a severe stress case). Because **275 partial refunds** exceed `orig_gmv − orig_discount`, we pro-rate discounts cleanly (`D08`).
  2. **Filter-safe allocation + avoidable vs. stranded cost:** In the dashboard, `allocated_fixed_cost` is **precomputed on full store-nights** before any filter runs — filtering to one hour or the control arm never dumps ₹2,300 onto a subset. And in scenarios D/E, we show both **avoidable** (`+₹0.47L` Bengaluru Paid) and **stranded** (`−₹14.98L`) cases because accounting allocation ≠ cash savings."

---

## Walkthrough Q3 — "Could the experiment result be wrong?" (60–75 sec)
- "Yes — we actively stress-tested **five** ways the result could mislead us:
  1. **Novelty decay (huge!):** The pooled **+14.85%** lift looks attractive until you inspect the 336,000 user-week panel: lift plunges from **+36.6% (Wk 1)** → **−0.03% (Wk 8, p = 0.994)** with a user-clustered OLS slope of **`−0.0034` ord/user/wk (`p = 5.4e-14`)**, while profit loss *worsens* every week (`−₹0.84` → **`−₹2.15/user`**).
  2. **Statistical power (MDE):** Week 8's 80%-power MDE is **±10.7%**, so we honestly *cannot* prove the true Week 8 effect is exactly zero — only that the big early surge evaporated.
  3. **SUTVA / rider congestion:** Could free-delivery demand spikes slow down control riders? Tested directly across store-night load quartiles: **zero congestion signal** (`r = +0.027`, `p = 0.427`; control delivery time is flat at `12.45–12.53 min`).
  4. **Randomization imbalance:** SRM is clean (`p = 0.339`), max `|SMD| = 0.031`. Tiny chance differences appear on pre-active share (`0.868` vs `0.858`, `p = 0.002`) and tenure (`p = 0.009`) due to `n = 42,000`, while pre-orders (`p = 0.826`) and pre-GMV (`p = 0.534`) match closely.
  5. **Subgroup targeting / Launch causality / Promo stacking:** Even under **BH-FDR correction**, **all 12 subgroups** lose profit significantly (`q < 0.0001`). `NIGHT15` stacked identically across arms (`18.0%` vs `18.3%`, `p = 0.592`, leaking ₹1.69L). And because **all 4 cities launched simultaneously**, we never claim a causal estimate for launching night delivery itself."

---

## Closing Bonus Highlights (20 sec)
- "In Bonus A, night adopters and non-night users order identically during the day (`3.44` vs `3.44`, DiD `p = 0.089` — no halo, no cannibalization). In Bonus B, a rolling-origin backtest selects the simple **7-Day Moving Average** (MAPE `3.2%`), projecting **+₹0.11L** (`95% PI: [+₹0.07L, +₹0.15L]`) for Bengaluru Paid over the next 4 weeks. And in the dashboard, judges can test assumptions live in our **CFO Policy Simulator** or interrogate metrics via our **guardrailed Ask-the-Data chat**."
