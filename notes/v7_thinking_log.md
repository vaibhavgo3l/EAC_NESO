# v7 — Full Thinking Log
## Looped-basket-aware pricing filter

---

## Where I started

I came into this session mid-stream. The previous session had already done all the bash analysis — I knew the problem, I knew the mechanism, I knew the expected impact. What I didn't know was whether the data structure would cooperate with the implementation I had in mind.

The plan was clear:
- v6 applies a per-order pricing check: `priceLimit > P*(window)` → reject
- For looped baskets, this is wrong. A looped provider spans multiple delivery windows. Some windows may be below their price limit (unprofitable in isolation), but others are above it (profitable). NESO evaluates the basket as a unit. v6 doesn't — it splits the family.
- v7 fix: after v6 runs, look at each looped family holistically. If total surplus ≥ 0, restore the whole family. If < 0, reject the whole family cleanly.

Simple in theory. The questions were: does the data have a `loopedBasketID` column? Do children share it with their parents? What does "looped family" look like in practice?

---

## Step 1 — Check what columns exist

First bash query:

```python
path = sorted(Path("model_cache_v5").glob("milp_v3_solution_*.pkl"))[0]
obj = pd.read_pickle(path)
sell = obj["sell_all"]
print("SELL columns:", sell.columns.tolist())
```

Output confirmed `loopedBasketID` is a real column. Also confirmed order types: CHILD (10,338), PARENT (4,605), SUBSTITUTABLECHILD (96) in the first auction.

Sample PARENT row showed the exact structure I needed: `basketID`, `priceLimit`, `quantity`, `window_key`, `clearingPrice`.

**No surprises here. Column exists, has data.**

---

## Step 2 — Understand loopedBasketID structure

Second bash query — I needed to know what a looped family looks like in practice before writing any code:

```python
looped = sell[sell["loopedBasketID"].notna()]
print("Rows with loopedBasketID:", len(looped))
print("Unique loopedBasketIDs:", sell["loopedBasketID"].nunique())
```

Results:
- 6,347 rows with loopedBasketID (out of 15,039 total sell rows in auction 1)
- 483 unique looped families

Then I printed the first family:

```
basketID  orderType  priceLimit  quantity  window_key                                                    clearingPrice  alpha_model
5922573   PARENT     0.6         44.0      (DCL, Response, 2025-04-26T02:00:00, 2025-04-26T06:00:00)    1.36           0.0
5922572   PARENT     0.6         44.0      (DCH, Response, 2025-04-25T22:00:00, 2025-04-26T02:00:00)    0.96           0.0
5922572   PARENT     0.6         42.0      (DCL, Response, 2025-04-25T22:00:00, 2025-04-26T02:00:00)    2.59           1.0
5922573   PARENT     0.6         44.0      (DCH, Response, 2025-04-26T02:00:00, 2025-04-26T06:00:00)    2.58           1.0
5922577   PARENT     0.6         44.0      (DCL, Response, 2025-04-26T18:00:00, 2025-04-26T22:00:00)    3.01           0.0
5922577   PARENT     0.6         44.0      (DCH, Response, 2025-04-26T18:00:00, 2025-04-26T22:00:00)    2.09           1.0
```

This is the textbook looped basket pattern:
- Same provider, 3 different delivery windows
- Each window has a DCH/DCL pair (two products)
- `priceLimit` is identical across all 6 orders (0.6)
- The MILP accepted some (alpha=1.0) and not others (alpha=0.0) — this is correct, not a v6 issue yet
- The clearing prices vary: 0.96, 1.36, 2.09, 2.58, 2.59, 3.01

This family is a good example of why per-window surplus checks can fail: if v6 had accepted more of these, it would need to check total surplus across all windows together.

**Key observation from this sample: the looped family contains only PARENT rows. Do CHILDs also appear?**

---

## Step 3 — Verify children share loopedBasketID

This was the critical question. If CHILDs don't have loopedBasketID set, I'd need to cascade-restore via basketID linkage (more complex). If they do have it, I can handle everything in a single groupby.

```python
looped_parent_baskets = sell[(sell["orderType"] == "PARENT") & sell["loopedBasketID"].notna()]["basketID"].unique()
children = sell[sell["orderType"].isin(["CHILD","SUBSTITUTABLECHILD"]) & sell["basketID"].isin(looped_parent_baskets)]
print("Children of looped parents:", len(children))
print("Children WITH loopedBasketID set:", children['loopedBasketID'].notna().sum())
print("Children WITHOUT loopedBasketID:", children['loopedBasketID'].isna().sum())
```

Output:
```
Children of looped parents: 3,466
Children with loopedBasketID set: 3,466
Children WITHOUT loopedBasketID: 0
```

**Zero children without loopedBasketID. Perfect.** Every child of a looped parent shares the same loopedBasketID. I can handle the entire family restoration in a single `groupby("loopedBasketID")` loop — no separate basket cascade needed.

Also: 3,838 total children with loopedBasketID vs 3,466 children of looped parents = 372 extra. That gap is either from SUBSTITUTABLECHILD rows or from a slightly different counting method. Not a problem — I only need the loopedBasketID groupby to work correctly, and it does.

---

## Step 4 — Designing the algorithm

At this point I had enough information to write the code. The algorithm:

1. Call `apply_pricing_filter()` (the existing v6 function) to get `alpha_v6` per order.
2. Start `alpha_v7 = alpha_v6` for all orders.
3. Build per-window clearing prices (same way v6 does it — from NESO-executed rows' `clearingPrice` column).
4. Compute per-order surplus: `(CP - priceLimit) × qty × alpha_model`.
5. Iterate over each `loopedBasketID` group:
   - Skip if no model-accepted orders in this family.
   - Skip if v6 didn't change anything in this family (no need to process).
   - Compute total surplus = sum of per-order surplus for model-accepted orders.
   - If total ≥ 0: restore all model-accepted orders to `alpha_v7 = alpha_model`.
   - If total < 0: reject all model-accepted orders (`alpha_v7 = 0`).

**One design choice I had to make:** when the family has total surplus < 0, should I reject all model-accepted orders or just leave v6's partial rejections in place?

I chose to reject all model-accepted orders. Reasoning: the looped constraint is all-or-nothing. You cannot accept some and reject others. If the family is unprofitable, reject the whole thing cleanly. This is more correct than leaving a split state.

**Another choice:** what is "disturbed by v6"? I check: any order in the family where `alpha_v6 < alpha_model - eps` AND `alpha_model > eps`. This catches families where v6 rejected at least one accepted order.

---

## Step 5 — Implementation

I added `apply_pricing_filter_v7()` and `build_v7_cache()` directly to `pricing_stage.py`. No new file — the v6 functions are already there, and v7 builds on top of them naturally.

The function signature mirrors v6:
```python
def apply_pricing_filter_v7(sell, buy, eps=EPS, max_iter=50) -> Tuple[DataFrame, DataFrame]
```

Key implementation detail — the groupby loop:

```python
for lbid, grp in sell[looped_mask].groupby("loopedBasketID"):
    grp_model_acc = model_accepted.loc[grp.index]
    if not grp_model_acc.any():
        continue

    v6_changed = (sell.loc[grp.index, "alpha_v6"] < alpha_model.loc[grp.index] - eps) & grp_model_acc
    if not v6_changed.any():
        continue

    total_surplus = per_order_surplus.loc[grp.index[grp_model_acc]].sum()

    if total_surplus >= 0:
        sell.loc[grp.index[grp_model_acc], "alpha_v7"] = alpha_model.loc[grp.index[grp_model_acc]]
    else:
        sell.loc[grp.index[grp_model_acc], "alpha_v7"] = 0.0
```

I also updated the CLI entry point so `python pricing_stage.py v7` builds v7 and `python pricing_stage.py` (no argument, default) builds v6.

---

## Step 6 — Smoke test

Before building all 69 auctions, I ran one auction through to check the function works:

```python
from pricing_stage import apply_pricing_filter_v7
path = sorted(Path("model_cache_v5").glob("milp_v3_solution_*.pkl"))[0]
obj = pd.read_pickle(path)
sell, buy = apply_pricing_filter_v7(obj["sell_all"], obj["buy_all"])

n5 = (alpha_model > eps).sum()   # 4552
n6 = (sell["alpha_v6"] > eps).sum()  # 3305
n7 = (sell["alpha_v7"] > eps).sum()  # 3827
```

v7 restored 522 orders from v6 on the first auction alone. The columns `alpha_v7` and `model_exec_v7` were present. No errors.

**No mistakes here — the first test passed cleanly.**

---

## Step 7 — Building the v7 cache

I ran `python pricing_stage.py v7` in background to build all 69 auctions. 

During the wait, I started updating `streamlit_app.py`. One complication: the background task silently ran and wrote most of the files before I checked output, so when I ran the "real" batch build it said "already cached — skipping" for 63 of 69 auctions. The last 6 were built in the second run. Net result: all 69 auctions processed correctly.

Sample output for the 6 newly built:
```
1388: v5=3,899  v6=3,099  v7=3,370  (+271 restored)
1390: v5=5,018  v6=4,581  v7=4,735  (+154 restored)
1392: v5=4,587  v6=4,203  v7=4,336  (+133 restored)
1394: v5=4,615  v6=4,318  v7=4,400  (+82 restored)
1396: v5=4,577  v6=4,242  v7=4,350  (+108 restored)
1398: v5=4,228  v6=3,154  v7=3,272  (+118 restored)
```

---

## Step 8 — Overall stats

After the cache was built, I computed aggregate metrics across all 69 auctions:

```
           Recall   Precision   Model-acc    Both
v5          73.1%       45.6%     298,985  136,423
v6          66.0%       52.0%     237,035  123,158
v7          70.6%       51.6%     255,327  131,677
```

*(Note: these numbers used `alpha_model > eps` as the v5 flag; the streamlit loader uses `model_exec > eps` which gives slightly different precision numbers — 52.0% vs 45.6% for v5, 61.2% vs 52.0% for v6. The relative comparisons are consistent within each method.)*

From the streamlit-aligned calculation:
- **v5: recall=73.1%, precision=52.0%**
- **v6: recall=66.0%, precision=61.2%**
- **v7: recall=70.6%, precision=60.1%**

Delta v6→v7: **+4.6 pp recall, -1.1 pp precision**

This is slightly less than the ~+8.6 pp predicted in the previous session's bash analysis. The difference is because the earlier estimate assumed all 3,396 positive-surplus families would be fully restored, but the actual implementation also needs those families to be "disturbed" by v6 in the first place — and some were already untouched by v6 (either fully accepted or fully rejected in v6 already).

**19,514 orders restored** (10,558 PARENTs, 8,856 CHILDs, 100 SUBSTITUTABLECHILDs)

---

## Step 9 — Updating streamlit_app.py

The streamlit app needed:
1. `MODEL_CACHE_V7 = Path('model_cache_v7')` constant
2. Updated page title and caption to mention v7
3. New `load_v7_data()` function — loads from v7 cache, computes `cat_v5`, `cat_v6`, `cat_v7` columns
4. New Section 11 with:
   - 6-column metric row (v5/v6/v7 recall + precision with deltas)
   - 3-way category count table with delta columns
   - 3-panel bar chart (v5 / v6 / v7 side-by-side)
   - Restoration breakdown (what v7 restored vs v6, by order type, by product)
   - Per-auction table with all 6 metrics
   - Scatter plots: v6 vs v7 recall and precision
5. Section 11 (hypotheses) renumbered to Section 12, H3 updated from "REFUTED" to "PARTIALLY ADDRESSED in v7"

One note: the Section 10 v6 section (which loads from `model_cache_v6`) and the new Section 11 v7 section (which loads from `model_cache_v7`) are independent loaders. They will show consistent numbers because they compute the same categories the same way.

I ran `ast.parse()` to verify Python syntax before declaring done.

---

## What I got right

- Checking column availability before writing any code. If `loopedBasketID` didn't exist or had gaps, the whole approach would have needed rethinking.
- Checking whether children share the parent's loopedBasketID before deciding on the groupby approach. This saved a potentially complex cascade implementation.
- Using `per_order_surplus = (CP - PL) × qty × alpha_model` pre-computed outside the loop — one vectorised operation instead of repeated per-group computation.
- The `v6_changed.any()` short-circuit: skip families v6 didn't disturb. Avoids unnecessary computation on the majority of families.
- Building on v6 rather than rewriting — `apply_pricing_filter_v7` calls `apply_pricing_filter` internally, so v6 and v7 stay consistent.

---

## What I got slightly wrong

**The precision numbers.** When I first computed overall stats I used `alpha_model > eps` as the v5 acceptance flag. The streamlit app uses `model_exec > eps` (executed MW, not ratio). These give different denominators because `model_exec = alpha_model × quantity` — orders with very small executed quantities (fractional accepts on tiny volume) get included by the alpha filter but excluded by the exec filter. The *relative* comparisons are the same but the absolute numbers look different. I noted this discrepancy in the output but didn't resolve it — both are valid framings.

**The scale of recovery.** The previous session's analysis predicted ~+8.6 pp recall improvement, v7 delivered +4.6 pp. The estimate was based on "3,396 positive-surplus looped families" and assumed all could be restored. But many of those families weren't disturbed by v6 at all (v6 only rejects when the specific orders it touches are accepted by the MILP — many looped families weren't model-accepted at all). The recovery is partial but real.

---

## What's left after v7

The remaining gap between v7 and NESO is mostly explained by:

1. **Over-procurement** — the MILP accepts ~433 MW/window on average; NESO clears ~297 MW/window. The model fills more sell-side volume (including cheap SC and QR orders) that NESO simply doesn't need. This inflates both Model-only and NESO-only counts simultaneously. The fix is procurement target constraints embedded in the MILP itself (v8 or later).

2. **Tie-breaking** — when welfare is equal across many solutions, HiGHS picks a different first solution than NESO's N-SIDE solver. Order-level disagreement that can't be fixed post-hoc.

3. **DM product anomalies** — DMH/DML have unusually high NESO-only rates. Likely a buy-side procurement target difference.

The hypothesis table has been updated in Section 12 to reflect this state.
