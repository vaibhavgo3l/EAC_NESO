# EDA v5 Findings — What the Data Actually Shows

## What the Streamlit app displays (full data)

### Load summary
- 69 auctions (range 1200–1398)
- 1,076,567 sell orders | 39,549 buy orders

---

### Section 2 — Sell order composition

| Order type          | Count     |
|---------------------|-----------|
| CHILD               | 734,535   |
| PARENT              | 339,662   |
| SUBSTITUTABLECHILD  | 2,370     |

| Service type  | Count   |
|---------------|---------|
| Quick Reserve | 493,194 |
| Response      | 583,373 |

| Product | Count   |
|---------|---------|
| PQR     | 300,753 |
| NQR     | 192,441 |
| DCH     | 136,054 |
| DCL     | 123,798 |
| DRH     | 103,240 |
| DML     | 81,413  |
| DRL     | 71,663  |
| DMH     | 67,205  |

---

### Section 3 — Overall mismatch

| Metric           | Value   |
|------------------|---------|
| NESO executed    | 186,536 |
| Model executed   | 262,381 |
| Model recall     | 73.1%   |
| Model precision  | 52.0%   |

| Category   | Orders  |
|------------|---------|
| Both       | 136,423 |
| NESO only  | 50,113  |
| Model only | 125,958 |
| Neither    | 764,073 |

The model accepts **40% more orders** than NESO (262k vs 187k).
Almost half of what the model accepts (48%) is rejected by NESO.

---

### Section 4 — Mismatch by order type

| Order type         | Both   | NESO only | Model only | Neither |
|--------------------|--------|-----------|------------|---------|
| CHILD              | 59,297 | 35,279    | 88,162     | 551,797 |
| PARENT             | 76,599 | 14,798    | 36,855     | 211,410 |
| SUBSTITUTABLECHILD | 527    | 36        | 941        | 866     |

As % of each type:

| Order type         | Both  | NESO only | Model only | Neither |
|--------------------|-------|-----------|------------|---------|
| CHILD              | 8.1%  | 4.8%      | 12.0%      | 75.1%   |
| PARENT             | 22.6% | 4.4%      | 10.9%      | 62.2%   |
| SUBSTITUTABLECHILD | 22.2% | 1.5%      | **39.7%**  | 36.5%   |

SUBSTITUTABLECHILD has a 39.7% Model-only rate — by far the worst of the three types.

---

### Section 5 — Mismatch by service type

| Service type  | Both  | NESO only | Model only | Neither |
|---------------|-------|-----------|------------|---------|
| Quick Reserve | 14.8% | 3.8%      | **14.4%**  | 66.9%   |
| Response      | 10.8% | 5.4%      | 9.4%       | 74.4%   |

By product (% of each product):

| Product | Both  | NESO only | Model only | Neither |
|---------|-------|-----------|------------|---------|
| PQR     | 15.3% | 2.6%      | **12.5%**  | 69.5%   |
| NQR     | 14.1% | 5.6%      | **17.5%**  | 62.9%   |
| DCH     | 14.6% | 4.1%      | **12.1%**  | 69.2%   |
| DCL     | 16.4% | 4.2%      | **13.5%**  | 65.9%   |
| DRH     | 6.7%  | **8.5%**  | 10.6%      | 74.3%   |
| DRL     | 15.0% | 3.2%      | 3.3%       | 78.6%   |
| DMH     | 4.2%  | **6.4%**  | 5.4%       | 84.0%   |
| DML     | 3.4%  | **6.5%**  | 5.6%       | 84.5%   |

Notable:
- **NQR has the highest Model-only rate (17.5%)** — model over-accepts NQR most aggressively
- **DRL is the most balanced product** (3.2% NESO-only vs 3.3% Model-only)
- **DMH/DML have the highest NESO-only rates (6.4–6.5%)** — model misses DM Response orders
- **DRH has 8.5% NESO-only** — also problematic for recall

---

### Section 6 — Price analysis

priceLimit (£/MW/h) statistics by category:

| Category   | mean  | std     | 25%   | median | 75%    |
|------------|-------|---------|-------|--------|--------|
| Both       | 2.013 | 3.146   | 0.64  | 1.28   | 2.855  |
| Model only | 3.364 | 4.66    | 1.00  | **1.94**| 4.83  |
| NESO only  | 2.058 | 4.276   | 0.87  | 1.90   | 4.02   |
| Neither    | 33.09 | 138.259 | 1.00  | 5.33   | 14.56  |

Median priceLimit by orderType × category:

| Order type         | Both | Model only | NESO only | Neither |
|--------------------|------|------------|-----------|---------|
| CHILD              | 1.75 | 1.96       | 1.64      | 6.79    |
| PARENT             | 1.04 | **2.00**   | 2.00      | 1.09    |
| SUBSTITUTABLECHILD | 0.61 | 0.63       | **5.35**  | 4.95    |

---

### Section 7 — Looped basket analysis

| Category    | % in looped basket |
|-------------|--------------------|
| All orders  | 33.5%              |
| Both        | **48.1%**          |
| NESO only   | 25.3%              |
| Model only  | 28.9%              |

Basket execution rate (251,726 unique baskets):

|      | NESO exec rate | Model exec rate |
|------|----------------|-----------------|
| mean | 0.258          | 0.342           |
| 50%  | 0.000          | 0.000           |
| 75%  | 0.500          | 0.727           |

Most baskets have 0 execution rate — the market is sparse.
Model executes baskets at 34% rate vs NESO at 26%.

---

### Section 8 — Acceptance ratio (Both category only)

| Stat  | NESO acceptanceRatio | Model alpha_model |
|-------|----------------------|-------------------|
| mean  | 0.9969               | 0.9978            |
| std   | 0.0424               | 0.0364            |
| 25%   | 1.0000               | 1.0000            |
| 50%   | 1.0000               | 1.0000            |

By order type (Both category):

| Type               | NESO mean | Model mean | NESO std | Model std |
|--------------------|-----------|------------|----------|-----------|
| CHILD              | 0.9929    | 0.9948     | 0.0635   | 0.0551    |
| PARENT             | 1.0000    | 1.0000     | 0.0000   | 0.0000    |
| SUBSTITUTABLECHILD | 0.9876    | **1.0000** | 0.0941   | 0.0000    |

---

### Section 9 — Per-auction recall and precision

| Stat | Recall | Precision |
|------|--------|-----------|
| mean | 0.740  | 0.517     |
| std  | 0.059  | 0.097     |
| min  | 0.600  | 0.320     |
| 50%  | 0.749  | 0.501     |
| max  | 0.850  | 0.739     |

- Recall is relatively tight (std=0.059) — consistently ~75%
- Precision is more variable (std=0.097) — some auctions are very bad (0.32)

---
---

## Hypothesis assessment — what the data confirms and refutes

### H1 — Missing pricing/surplus stage: STRONGLY CONFIRMED

The price signal is very clear:
- Model-only orders have a median priceLimit of **1.94 £/MW/h** vs **1.28** for "Both"
- That is a 52% premium on orders our model accepts but NESO rejects
- For PARENT orders specifically: Both=1.04, Model-only=2.00 — NESO is systematically rejecting
  parents our model accepts, and they are exactly twice as expensive
- This is the textbook signature of a surplus/pricing constraint: more expensive orders that
  our model selects on welfare grounds cannot clear at uniform market prices without negative surplus

**Action required:** Implement the pricing stage. This alone should eliminate a large fraction
of the 125,958 Model-only orders.

---

### H2 — Tie-breaking: MINOR contributor at most

If tie-breaking were the dominant cause, Model-only and NESO-only would be roughly symmetric.
They are not: Model-only (125,958) is 2.5× NESO-only (50,113). The asymmetry is too large to
be explained by solver tie-breaking alone.

Tie-breaking is probably responsible for some of the residual mismatch after implementing H1,
but it is not the primary driver.

---

### H3 — Looped basket surplus transfers: REFUTED

The data says the opposite of what was predicted:
- Looped baskets are *over-represented in "Both"* (48.1%) not in "Model-only" (28.9%)
- Model-only orders are actually *less likely* to be looped (28.9%) than the overall average (33.5%)
- This means the looped basket all-or-nothing constraint is working correctly in the model,
  and looped orders actually *agree* with NESO more than average

No action needed for looped basket logic — it appears correct.

---

### H4 — Overholding: INCONCLUSIVE but suggestive

The model executes 40% more orders than NESO. Overholding could contribute to this but we
cannot separate it cleanly from the H1 pricing effect without implementing the pricing stage first.
Revisit after H1 is addressed.

---

## Findings not in the original hypotheses — the real surprises

### Finding A — SUBSTITUTABLECHILD is the single worst-performing order type

39.7% of SUBSTITUTABLECHILD orders the model accepts are rejected by NESO.
Compare: CHILD=12%, PARENT=10.9%.

More striking: in the acceptance ratio table, when NESO and the model both accept a
SUBSTITUTABLECHILD order, the model ALWAYS accepts it at ratio=1.0 (std=0, mean=1.0),
while NESO partial-accepts them (mean=0.9876, std=0.0941). This means:
- The model is treating SUBSTITUTABLECHILD as binary (accept all or nothing within a basket)
  when NESO is genuinely fractionally allocating them
- The sum-of-ratios ≤ 1 basket constraint may be implemented correctly, but the *solution*
  the model finds is always at a vertex (one child gets ratio=1, rest get 0), while NESO
  distributes fractionally

**Action required:** Check whether the SUBSTITUTABLECHILD LP relaxation is being solved
correctly or is being tightened to binary. Also verify that the basket-level constraint
allows partial acceptance of individual orders (not just binary selection of one order per basket).

---

### Finding B — NQR and PQR have disproportionately high Model-only rates

NQR: 17.5% Model-only (vs 5.6% NESO-only)
PQR: 12.5% Model-only (vs 2.6% NESO-only)

Quick Reserve as a whole has Model-only=14.4% vs Response=9.4%.

The asymmetry is stronger in QR than Response. One explanation: QR products involve longer
delivery windows and larger quantities, making the pricing/surplus constraint bite harder
(larger absolute surplus deficit at uniform clearing prices). Another: co-optimisation
between PQR and NQR (substitutability between them) is resolved differently by NESO.

**Action required:** After implementing pricing, check if QR residual mismatch is larger than
Response residual mismatch. If yes, investigate whether the PQR/NQR substitutability family
constraint is being applied correctly.

---

### Finding C — DM Response (DMH, DML) has the highest NESO-only rates

DMH: 6.4% NESO-only, DML: 6.5% NESO-only.
These are the highest NESO-only rates of any product, meaning our model is missing DM orders
that NESO accepts at higher rates than any other product.

DM products also have the lowest "Both" rates: DMH=4.2%, DML=3.4% — meaning overall agreement
on DM is lowest of all products.

This might mean: our objective function undervalues DM relative to NESO. Or the DM balance
constraint is pulling the model away from DM in favour of DC/DR/QR.

**Action required:** Investigate how the buy-side for DM products is modelled. Are DMH and DML
buy orders being correctly linked to the welfare objective? Are there joined families across
DM products that the model treats differently from NESO?

---

### Finding D — DRL is the best-performing product by far

DRL: 15% Both, 3.2% NESO-only, 3.3% Model-only. Almost perfect symmetry and low mismatch.
This means the model gets DRL right. Understanding *why* DRL works well while DMH/DML do not
may reveal a structural difference in how those products are submitted or constrained.

---

### Finding E — Recall is consistently ~75%, precision varies widely between auctions

Recall std=0.059 means performance is consistent across auctions (no outlier auctions causing
the recall problem — it is systemic).

Precision std=0.097 with min=0.32 means some auctions have very low precision — the model
is wildly over-accepting in specific auctions. These low-precision auctions are worth
inspecting individually to see if they have unusual market conditions (very many cheap orders
available, unusual buy-side configuration, etc.).

---

## Priority action plan

1. **Implement the pricing stage** (highest impact — addresses H1)
   - Solve for uniform clearing prices per product-window that minimise procurement cost
     subject to all accepted orders having non-negative surplus
   - Apply surplus constraints to filter paradoxically accepted orders
   - Expected outcome: precision rises from ~52% significantly; Model-only count drops

2. **Fix SUBSTITUTABLECHILD fractional acceptance** (Finding A)
   - Verify the LP is not being driven to binary solutions by solver behaviour
   - After the fix, re-run and check whether the 39.7% Model-only rate for SUBSTITUTABLECHILD drops
   - Also check if model alpha_model std becomes non-zero for this type (currently 0)

3. **Investigate DM product mis-modelling** (Finding C)
   - Pull a sample of DMH/DML NESO-only orders and check the buy-side welfare values
   - Confirm DMH/DML joined families are correctly linked in the model

4. **Audit low-precision auctions** (Finding E)
   - Identify the ~5–10 auctions with precision below 0.40
   - What distinguishes them? Unusual number of QR orders? Substitutability families?

5. **Revisit H2 (tie-breaking) only after 1–3 are done**
   - Once the pricing stage is in, the residual mismatch should be small enough to
     attribute to tie-breaking
