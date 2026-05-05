"""
precompute.py
=============
Reads the large model-cache pkl files once and writes compact pre-aggregated
parquet files to data/ that streamlit_app.py reads at runtime.

Run after each new model version:
    python precompute.py

All outputs combined should be well under 1 MB.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-4
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

VERSIONS = ["v5", "v6", "v7", "v8", "v9"]
CAT_ORDER = ["Both", "NESO only", "Model only", "Neither"]


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_cache(glob: str) -> pd.DataFrame:
    parts = []
    for p in sorted(Path(".").glob(glob)):
        obj = pd.read_pickle(p)
        aid = obj.get("auction_id", int(p.stem.split("_")[-1]))
        s = obj["sell_all"].copy()
        s["auction_id"] = aid
        parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").fillna(0)


def _box_stats(series: pd.Series) -> dict:
    """5-number summary + IQR fences for a Plotly pre-computed box."""
    s = series.dropna()
    if s.empty:
        return dict(q1=np.nan, median=np.nan, q3=np.nan,
                    lowerfence=np.nan, upperfence=np.nan, mean=np.nan)
    q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
    iqr = q3 - q1
    return dict(
        q1=q1, median=med, q3=q3,
        lowerfence=float(s[s >= q1 - 1.5 * iqr].min()),
        upperfence=float(s[s <= q3 + 1.5 * iqr].max()),
        mean=float(s.mean()),
    )


def _hist_bins(series: pd.Series, n: int = 30) -> pd.DataFrame:
    """Return a two-column DataFrame of (bin_midpoint, count) for a histogram."""
    s = series.dropna()
    if s.empty:
        return pd.DataFrame({"x": [], "count": []})
    counts, edges = np.histogram(s, bins=n)
    mids = 0.5 * (edges[:-1] + edges[1:])
    return pd.DataFrame({"x": mids.astype("float32"), "count": counts.astype("int32")})


def _cat_vec(neso: pd.Series, flag: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(neso & flag, "Both",
        np.where(neso,        "NESO only",
        np.where(flag,        "Model only", "Neither"))),
        index=neso.index, dtype="category",
    )


# ─────────────────────────────────────────────────────────────────────────────
# load raw data
# ─────────────────────────────────────────────────────────────────────────────

print("Loading v5 cache (base)...")
raw5 = _load_cache("model_cache_v5/milp_v3_solution_*.pkl")
for c in ["priceLimit", "acceptanceRatio", "alpha_model", "model_exec", "executedQuantity"]:
    raw5[c] = _num(raw5, c)
raw5["neso_exec"]       = raw5["executedQuantity"] > 0
raw5["model_exec_flag"] = raw5["model_exec"] > EPS
raw5["has_loop"]        = raw5["loopedBasketID"].notna()
raw5["cat_v5"]          = _cat_vec(raw5["neso_exec"], raw5["model_exec_flag"])
print(f"  {raw5['auction_id'].nunique()} auctions, {len(raw5):,} orders")

print("Loading v7 cache (v6+v7 flags)...")
raw7 = _load_cache("model_cache_v7/milp_v7_solution_*.pkl")
if not raw7.empty:
    raw7["model_v6_flag"] = _num(raw7, "model_exec_v6") > EPS
    raw7["model_v7_flag"] = _num(raw7, "model_exec_v7") > EPS
    join7 = raw7[["auction_id", "orderID", "model_v6_flag", "model_v7_flag"]]
    raw5 = raw5.merge(join7, on=["auction_id", "orderID"], how="left")
    raw5["model_v6_flag"] = raw5["model_v6_flag"].fillna(False)
    raw5["model_v7_flag"] = raw5["model_v7_flag"].fillna(False)
else:
    raw5["model_v6_flag"] = False
    raw5["model_v7_flag"] = False

raw5["cat_v6"] = _cat_vec(raw5["neso_exec"], raw5["model_v6_flag"])
raw5["cat_v7"] = _cat_vec(raw5["neso_exec"], raw5["model_v7_flag"])

print("Loading v9 cache (v8+v9 flags)...")
raw9 = _load_cache("model_cache_v9/milp_v9_solution_*.pkl")
if not raw9.empty:
    raw9["model_v8_flag"] = _num(raw9, "model_exec_v8") > EPS
    raw9["model_v9_flag"] = _num(raw9, "model_exec_v9") > EPS
    if "eligible_v8" not in raw9.columns:
        raw9["eligible_v8"] = True
    cols9 = ["auction_id", "orderID", "model_v8_flag", "model_v9_flag", "eligible_v8"]
    join9 = raw9[[c for c in cols9 if c in raw9.columns]]
    raw5 = raw5.merge(join9, on=["auction_id", "orderID"], how="left")
    raw5["model_v8_flag"] = raw5["model_v8_flag"].fillna(False)
    raw5["model_v9_flag"] = raw5["model_v9_flag"].fillna(False)
    raw5["eligible_v8"]   = raw5["eligible_v8"].fillna(True)
else:
    raw5["model_v8_flag"] = False
    raw5["model_v9_flag"] = False
    raw5["eligible_v8"]   = True

raw5["cat_v8"] = _cat_vec(raw5["neso_exec"], raw5["model_v8_flag"])
raw5["cat_v9"] = _cat_vec(raw5["neso_exec"], raw5["model_v9_flag"])

sell = raw5  # shorthand


# ─────────────────────────────────────────────────────────────────────────────
# sections 2-5  ·  order-book composition and mismatch counts
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating sections 2-5...")

def _counts_table(groupby_cols: list[str]) -> pd.DataFrame:
    return (sell.groupby(groupby_cols, observed=True).size()
            .reset_index(name="count"))

order_type_counts   = _counts_table(["orderType"])
service_type_counts = _counts_table(["serviceType"])
product_counts      = _counts_table(["auctionProduct"]).sort_values("count", ascending=False)

mismatch_by_type    = _counts_table(["orderType", "cat_v5"])
mismatch_by_service = _counts_table(["serviceType", "cat_v5"])
mismatch_by_product = _counts_table(["auctionProduct", "cat_v5"])

for df, name in [
    (order_type_counts,   "order_type_counts"),
    (service_type_counts, "service_type_counts"),
    (product_counts,      "product_counts"),
    (mismatch_by_type,    "mismatch_by_type"),
    (mismatch_by_service, "mismatch_by_service"),
    (mismatch_by_product, "mismatch_by_product"),
]:
    df.to_parquet(DATA_DIR / f"{name}.parquet", index=False, compression="snappy")


# ─────────────────────────────────────────────────────────────────────────────
# section 3  ·  overall agreement metrics (scalars stored as 1-row df)
# ─────────────────────────────────────────────────────────────────────────────
neso_total  = int(sell["neso_exec"].sum())
model_total = int(sell["model_exec_flag"].sum())
both_total  = int((sell["neso_exec"] & sell["model_exec_flag"]).sum())

pd.DataFrame([{
    "n_auctions":   int(sell["auction_id"].nunique()),
    "n_sell_orders": len(sell),
    "neso_total":   neso_total,
    "model_total":  model_total,
    "both_total":   both_total,
}]).to_parquet(DATA_DIR / "overall_metrics.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# section 6  ·  price analysis — box stats + median table
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating section 6 (price analysis)...")

price_box_rows = []
for cat in CAT_ORDER:
    stats = _box_stats(sell[sell["cat_v5"] == cat]["priceLimit"])
    price_box_rows.append({"category": cat, **stats})
pd.DataFrame(price_box_rows).to_parquet(DATA_DIR / "price_box.parquet", index=False)

price_median_by_type = (sell.groupby(["orderType", "cat_v5"], observed=True)["priceLimit"]
                        .median().unstack(fill_value=np.nan).round(3).reset_index())
price_median_by_type.to_parquet(DATA_DIR / "price_median_by_type.parquet", index=False)

price_describe = (sell.groupby("cat_v5", observed=True)["priceLimit"]
                  .describe().round(3).reset_index())
price_describe.to_parquet(DATA_DIR / "price_describe.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# section 7  ·  basket and loop analysis
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating section 7 (baskets)...")

loop_stats = pd.DataFrame([{
    "group": label,
    "loop_share": sell[mask]["has_loop"].mean() if mask is not None else sell["has_loop"].mean(),
} for label, mask in [
    ("All orders",  None),
    ("Both",        sell["cat_v5"] == "Both"),
    ("NESO only",   sell["cat_v5"] == "NESO only"),
    ("Model only",  sell["cat_v5"] == "Model only"),
]])
loop_stats.to_parquet(DATA_DIR / "loop_stats.parquet", index=False)

basket_stats = sell.groupby("basketID", observed=True).agg(
    total_orders=("orderID", "count"),
    neso_exec_orders=("neso_exec", "sum"),
    model_exec_orders=("model_exec_flag", "sum"),
).reset_index()
basket_stats["neso_exec_rate"]  = basket_stats["neso_exec_orders"] / basket_stats["total_orders"]
basket_stats["model_exec_rate"] = basket_stats["model_exec_orders"] / basket_stats["total_orders"]

basket_describe = basket_stats[["neso_exec_rate", "model_exec_rate"]].describe().round(3).reset_index()
basket_describe.to_parquet(DATA_DIR / "basket_describe.parquet", index=False)

# histogram bins for basket exec rates
for col, name in [("neso_exec_rate", "basket_hist_neso"), ("model_exec_rate", "basket_hist_model")]:
    _hist_bins(basket_stats[col]).to_parquet(DATA_DIR / f"{name}.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# section 8  ·  acceptance ratio analysis
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating section 8 (acceptance ratios)...")

both_exec = sell[sell["cat_v5"] == "Both"]

for col, name in [("acceptanceRatio", "ar_neso"), ("alpha_model", "ar_model")]:
    _hist_bins(both_exec[col]).to_parquet(DATA_DIR / f"{name}_hist.parquet", index=False)

ar_describe = pd.DataFrame({
    "acceptanceRatio": both_exec["acceptanceRatio"].describe().round(4),
    "alpha_model":     both_exec["alpha_model"].describe().round(4),
}).reset_index()
ar_describe.to_parquet(DATA_DIR / "ar_describe.parquet", index=False)

ar_by_type = (both_exec.groupby("orderType", observed=True)
              [["acceptanceRatio", "alpha_model"]].describe().round(4).reset_index())
ar_by_type.to_parquet(DATA_DIR / "ar_by_ordertype.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# section 9 & 10-13  ·  per-auction recall/precision for all versions
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating per-auction metrics (all versions)...")

per_rows = []
for aid, grp in sell.groupby("auction_id"):
    row: dict = {"auction_id": int(aid), "neso": int(grp["neso_exec"].sum())}
    for v in VERSIONS:
        flag_col = "model_exec_flag" if v == "v5" else f"model_v{v[1:]}_flag"
        cat_col  = "cat_v5" if v == "v5" else f"cat_{v}"
        both  = int((grp[cat_col] == "Both").sum())
        model = int(grp[cat_col].isin(["Both", "Model only"]).sum())
        neso_  = row["neso"]
        row[f"both_{v}"]  = both
        row[f"model_{v}"] = model
        row[f"recall_{v}"]    = both / neso_  if neso_ else np.nan
        row[f"precision_{v}"] = both / model  if model else np.nan
    per_rows.append(row)

per_auction = pd.DataFrame(per_rows)
per_auction.to_parquet(DATA_DIR / "per_auction.parquet", index=False)

# histogram bins for per-auction v5 recall/precision
for col, name in [("recall_v5", "recall_v5"), ("precision_v5", "precision_v5")]:
    _hist_bins(per_auction[col]).to_parquet(DATA_DIR / f"{name}_hist.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# sections 10-13  ·  version category counts + removed/restored details
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-aggregating version category counts...")

cat_counts_rows = []
for v in VERSIONS:
    cat_col = "cat_v5" if v == "v5" else f"cat_{v}"
    vc = sell[cat_col].value_counts()
    for cat in CAT_ORDER:
        cat_counts_rows.append({"version": v, "category": cat, "count": int(vc.get(cat, 0))})
pd.DataFrame(cat_counts_rows).to_parquet(DATA_DIR / "cat_counts.parquet", index=False)

# section 10: what the v6 pricing filter removed
removed_v6 = sell[sell["model_exec_flag"] & ~sell["model_v6_flag"]].copy()
removed_v6["was_neso"] = np.where(removed_v6["neso_exec"], "NESO accepted", "Model only")

pd.DataFrame([{
    "n_removed": len(removed_v6),
    "pct_of_model_accepted": len(removed_v6) / sell["model_exec_flag"].sum(),
    "n_removed_neso":  int(removed_v6["neso_exec"].sum()),
    "n_removed_model": int((~removed_v6["neso_exec"]).sum()),
}]).to_parquet(DATA_DIR / "v6_removed_summary.parquet", index=False)

(removed_v6.groupby(["orderType", "was_neso"], observed=True).size()
 .reset_index(name="count")
 .to_parquet(DATA_DIR / "v6_removed_by_type.parquet", index=False))

(removed_v6.groupby(["auctionProduct", "was_neso"], observed=True).size()
 .reset_index(name="count")
 .to_parquet(DATA_DIR / "v6_removed_by_product.parquet", index=False))

# box stats: retained vs removed by v6 filter
retained_v6 = sell[sell["model_v6_flag"]]
v6_price_box = pd.DataFrame([
    {"group": "Retained by v6",          **_box_stats(retained_v6["priceLimit"])},
    {"group": "Removed by pricing filter", **_box_stats(removed_v6["priceLimit"])},
])
v6_price_box.to_parquet(DATA_DIR / "v6_price_box.parquet", index=False)

# section 11: what v7 restored
restored_v7 = sell[sell["model_v7_flag"] & ~sell["model_v6_flag"]].copy()
pd.DataFrame([{
    "n_restored": len(restored_v7),
    "n_restored_neso":  int(restored_v7["neso_exec"].sum()),
    "n_restored_model": int((~restored_v7["neso_exec"]).sum()),
}]).to_parquet(DATA_DIR / "v7_restored_summary.parquet", index=False)

(restored_v7["orderType"].value_counts().reset_index()
 .rename(columns={"count": "restored_count"})
 .to_parquet(DATA_DIR / "v7_restored_by_type.parquet", index=False))

(restored_v7["auctionProduct"].value_counts().reset_index()
 .rename(columns={"count": "restored_count"})
 .to_parquet(DATA_DIR / "v7_restored_by_product.parquet", index=False))

# section 12: v8 pre-filter coverage
n_total = len(sell)
n_elig  = int(sell["eligible_v8"].sum())
pd.DataFrame([{
    "n_total":   n_total,
    "n_elig":    n_elig,
    "n_blocked": n_total - n_elig,
}]).to_parquet(DATA_DIR / "v8_prefilter_summary.parquet", index=False)

(sell[~sell["eligible_v8"]]["orderType"].value_counts().reset_index()
 .rename(columns={"count": "pre_filtered"})
 .to_parquet(DATA_DIR / "v8_blocked_by_type.parquet", index=False))


# ─────────────────────────────────────────────────────────────────────────────
# section 14  ·  clearing prices — box stats + summary table
# ─────────────────────────────────────────────────────────────────────────────
print("Computing clearing prices (section 14)...")
cp_rows = []
for f in sorted(Path("model_cache_v8").glob("milp_v8_solution_*.pkl")):
    aid = int(f.stem.split("_")[-1])
    obj = pd.read_pickle(f)
    s = obj.get("sell_all")
    if s is None or s.empty:
        continue
    for wk, grp in s.groupby("window_key"):
        product, stype = wk[0], wk[1]
        neso_cp_vals = grp["clearingPrice"].dropna() if "clearingPrice" in grp.columns else pd.Series(dtype=float)
        neso_cp = float(neso_cp_vals.iloc[0]) if not neso_cp_vals.empty else np.nan

        def _mcp(col: str) -> float:
            acc = grp[pd.to_numeric(grp.get(col, 0), errors="coerce").fillna(0) > EPS]
            return float(pd.to_numeric(acc["priceLimit"], errors="coerce").max()) if not acc.empty else np.nan

        cp_rows.append({
            "auction_id": aid, "product": product, "serviceType": stype,
            "neso_cp": neso_cp, "model_cp_v5": _mcp("alpha_model"), "model_cp_v8": _mcp("alpha_v8"),
        })

cp_df = pd.DataFrame(cp_rows)

v9_cp_rows = []
for f in sorted(Path("model_cache_v9").glob("milp_v9_solution_*.pkl")):
    aid = int(f.stem.split("_")[-1])
    obj = pd.read_pickle(f)
    s = obj.get("sell_all")
    if s is None or s.empty:
        continue
    for wk, grp in s.groupby("window_key"):
        product, stype = wk[0], wk[1]
        acc = grp[pd.to_numeric(grp.get("alpha_v9", 0), errors="coerce").fillna(0) > EPS]
        v9_cp = float(pd.to_numeric(acc["priceLimit"], errors="coerce").max()) if not acc.empty else np.nan
        v9_cp_rows.append({"auction_id": aid, "product": product, "serviceType": stype, "model_cp_v9": v9_cp})

if v9_cp_rows:
    cp_df = cp_df.merge(pd.DataFrame(v9_cp_rows), on=["auction_id", "product", "serviceType"], how="left")
else:
    cp_df["model_cp_v9"] = np.nan

# box stats per product per version
cp_box_rows = []
for prod in cp_df["product"].unique():
    sub = cp_df[cp_df["product"] == prod]
    for label, col in [("NESO", "neso_cp"), ("v5", "model_cp_v5"), ("v8", "model_cp_v8"), ("v9", "model_cp_v9")]:
        if col in sub.columns:
            stats = _box_stats(sub[col])
            cp_box_rows.append({"product": prod, "version": label, **stats})
pd.DataFrame(cp_box_rows).to_parquet(DATA_DIR / "cp_box.parquet", index=False)

# summary table: mean + median by product × serviceType
version_cols = {"v5": "model_cp_v5", "v8": "model_cp_v8", "v9": "model_cp_v9"}
agg_cols = ["neso_cp"] + [c for c in version_cols.values() if c in cp_df.columns]
cp_summary = cp_df.groupby(["product", "serviceType"])[agg_cols].agg(["mean", "median"]).round(2)
cp_summary.columns = [f"{'NESO' if c == 'neso_cp' else c.replace('model_cp_', '')} {stat}"
                      for c, stat in cp_summary.columns]
cp_summary = cp_summary.reset_index()
cp_summary.to_parquet(DATA_DIR / "cp_summary.parquet", index=False)

# delta table
delta_rows = []
for prod, grp in cp_df.groupby("product"):
    row = {"product": prod, "NESO mean": round(grp["neso_cp"].mean(), 2)}
    for v, c in version_cols.items():
        if c in grp.columns:
            row[f"Δ {v}"] = round(grp[c].mean() - grp["neso_cp"].mean(), 2)
    delta_rows.append(row)
pd.DataFrame(delta_rows).to_parquet(DATA_DIR / "cp_delta.parquet", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# summary
# ─────────────────────────────────────────────────────────────────────────────
files = list(DATA_DIR.glob("*.parquet"))
total_kb = sum(f.stat().st_size for f in files) / 1024
print(f"\nDone — {len(files)} parquet files, {total_kb:.0f} KB total")
for f in sorted(files):
    print(f"  {f.name:45s}  {f.stat().st_size / 1024:6.1f} KB")
