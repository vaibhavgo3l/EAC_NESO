"""
neso_compliance.py
==================
Audit NESO's actual auction outputs against the stated EAC algorithm rules.

Run:
    python neso_compliance.py            # build compliance_cache/ for all auctions
    python neso_compliance.py --force    # overwrite existing cache

Rules tested
------------
P1  Pricing consistency    accepted sell with priceLimit > clearingPrice
L1  Looped equal alpha     all parents in a looped family share the same alpha
S1  Subst-child sum        sum of SUBSTITUTABLECHILD alphas per basket <= 1
C1  Concomitant (strict)   same (auctionUnit, product, serviceType) has <= 1 accepted parent at any time
C2  Cross-product concur   same auctionUnit accepted for MULTIPLE products in same window (informational)
J1  Joined buy family      all buy orders in a joined family share the same alpha
VOL Volume targets         analysis of per-window procurement volumes

Notes
-----
B1 (supply-demand balance) at the per-product level is intentionally omitted.
NESO providers submit separate baskets for DCH and DCL from the same physical
unit; NESO can accept both, meaning per-product sell != per-product buy.
The balance constraint likely holds at a higher aggregation level that does not
map cleanly to the raw order data.

Data artefact: raw NESO data contains exact duplicate rows.  All rule checks
first deduplicate on all columns (matching the milp_model.py pre-processing).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NESO_DIR = Path("neso_cache_v1")
CACHE_DIR = Path("compliance_cache")
EPS = 1e-4


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load(aid: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    obj = pd.read_pickle(NESO_DIR / f"neso_buy_sell_{aid}.pkl")
    if isinstance(obj, (tuple, list)):
        buy, sell = obj[0].copy(), obj[1].copy()
    else:
        buy = obj.get("buy_all") or obj.get("buy")
        sell = obj.get("sell_all") or obj.get("sell")
        buy, sell = buy.copy(), sell.copy()

    for col in ["quantity", "priceLimit", "executedQuantity", "acceptanceRatio",
                "basketID", "loopedBasketID"]:
        if col in sell.columns:
            sell[col] = pd.to_numeric(sell[col], errors="coerce")

    for col in ["quantity", "price", "executedQuantity", "acceptanceRatio",
                "joinedFamily", "substitutabilityFamily", "clearingPrice"]:
        if col in buy.columns:
            buy[col] = pd.to_numeric(buy[col], errors="coerce")

    # Deduplicate (matching milp_model.py behaviour)
    sell_cols = [c for c in sell.columns if not str(c).startswith("_")]
    sell = sell.drop_duplicates(subset=sell_cols).reset_index(drop=True)
    buy_cols = [c for c in buy.columns if not str(c).startswith("_")]
    buy = buy.drop_duplicates(subset=buy_cols).reset_index(drop=True)

    sell["window_key"] = list(zip(
        sell["auctionProduct"].astype(str),
        sell["serviceType"].astype(str),
        sell["deliveryStart"].astype(str),
        sell["deliveryEnd"].astype(str),
    ))
    buy["window_key"] = list(zip(
        buy["auctionProduct"].astype(str),
        buy["serviceType"].astype(str),
        buy["deliveryStart"].astype(str),
        buy["deliveryEnd"].astype(str),
    ))

    # derived alpha = executedQty / qty
    sell["_alpha"] = (
        sell["executedQuantity"].fillna(0) / sell["quantity"].clip(lower=EPS)
    ).clip(0, 1)
    buy["_alpha"] = (
        buy["executedQuantity"].fillna(0) / buy["quantity"].clip(lower=EPS)
    ).clip(0, 1)

    sell["_ot"] = sell["orderType"].astype(str).str.strip().str.upper()

    return buy, sell


# ---------------------------------------------------------------------------
# individual rule checkers
# ---------------------------------------------------------------------------

def _rule_P1(sell: pd.DataFrame) -> dict:
    """Pricing consistency: accepted with priceLimit > clearingPrice."""
    if "clearingPrice" not in sell.columns:
        return {"tested": False}

    acc = sell[sell["_alpha"] > EPS]
    cp = acc["clearingPrice"].fillna(np.nan)
    pl = acc["priceLimit"].fillna(np.nan)

    paradox_mask = (pl > cp + EPS) & cp.notna()
    paradox_count = int(paradox_mask.sum())
    total_accepted = len(acc)

    excess = (pl - cp).clip(lower=0)
    paradox_excess_mean = float(excess[paradox_mask].mean()) if paradox_count else 0.0
    paradox_excess_max = float(excess[paradox_mask].max()) if paradox_count else 0.0

    by_type: dict = {}
    if paradox_count:
        for ot, grp in acc[paradox_mask].groupby("_ot"):
            by_type[str(ot)] = int(len(grp))

    # By product
    by_product: dict = {}
    if paradox_count and "auctionProduct" in acc.columns:
        for prod, grp in acc[paradox_mask].groupby("auctionProduct"):
            by_product[str(prod)] = int(len(grp))

    return {
        "tested": True,
        "total_accepted": total_accepted,
        "paradox_count": paradox_count,
        "paradox_rate": paradox_count / max(1, total_accepted),
        "excess_mean": paradox_excess_mean,
        "excess_max": paradox_excess_max,
        "by_order_type": by_type,
        "by_product": by_product,
    }


def _rule_L1(sell: pd.DataFrame) -> dict:
    """Looped basket: all parents in a loop should share the same alpha."""
    if "loopedBasketID" not in sell.columns:
        return {"tested": False}

    loop_parents = sell[
        sell["loopedBasketID"].notna() & (sell["_ot"] == "PARENT")
    ][["loopedBasketID", "basketID", "_alpha"]].copy()

    if loop_parents.empty:
        return {"tested": True, "loop_families": 0, "unequal_families": 0, "violation_rate": 0.0}

    # One row per basket per family (max alpha across windows)
    loop_per_basket = (
        loop_parents.groupby(["loopedBasketID", "basketID"])["_alpha"]
        .max().reset_index()
    )

    grp = loop_per_basket.groupby("loopedBasketID")["_alpha"]
    n_families = len(grp)

    def _violates(alphas: pd.Series) -> bool:
        if alphas.max() < EPS:
            return False  # all rejected — consistent
        return (alphas.max() - alphas.min()) > EPS

    family_violations = grp.apply(_violates)
    unequal = int(family_violations.sum())

    violated_details: list = []
    for lbid, df_fam in loop_per_basket.groupby("loopedBasketID"):
        alphas = df_fam["_alpha"]
        if _violates(alphas):
            violated_details.append({
                "loopedBasketID": float(lbid),
                "n_baskets": int(len(alphas)),
                "alpha_min": float(alphas.min()),
                "alpha_max": float(alphas.max()),
            })

    return {
        "tested": True,
        "loop_families": n_families,
        "unequal_families": unequal,
        "violation_rate": unequal / max(1, n_families),
        "violated_details": violated_details[:20],
    }


def _rule_S1(sell: pd.DataFrame) -> dict:
    """Substitutable children: sum of alphas per basket <= 1."""
    subst = sell[sell["_ot"].str.replace(" ", "") == "SUBSTITUTABLECHILD"]
    if subst.empty:
        return {"tested": True, "baskets": 0, "violated": 0, "violation_rate": 0.0}

    grp = subst.groupby("basketID")["_alpha"].sum()
    baskets = len(grp)
    violated = int((grp > 1 + EPS).sum())

    return {
        "tested": True,
        "baskets": baskets,
        "violated": violated,
        "violation_rate": violated / max(1, baskets),
        "max_sum": float(grp.max()) if baskets else 0.0,
    }


def _rule_C1_C2(sell: pd.DataFrame) -> dict:
    """
    C1 (strict): same (auctionUnit, product, serviceType) has >1 accepted parent
         in an overlapping time window — this is a true concomitant violation.
    C2 (informational): same auctionUnit accepted for MULTIPLE different products
         simultaneously — this likely reflects multi-product physical capability,
         not a rule breach, but it makes our MILP too restrictive.
    """
    par_acc = sell[(sell["_ot"] == "PARENT") & (sell["_alpha"] > EPS)].copy()
    if par_acc.empty:
        return {
            "tested": True,
            "C1_overlap_pairs": 0, "C1_violated_units": 0, "C1_violation_rate": 0.0,
            "C2_multi_product_units": 0, "C2_total_units": 0, "C2_rate": 0.0,
        }

    par_acc["_start"] = pd.to_datetime(par_acc["deliveryStart"], errors="coerce")
    par_acc["_end"] = pd.to_datetime(par_acc["deliveryEnd"], errors="coerce")
    par_acc = par_acc.dropna(subset=["_start", "_end"])
    par_acc = par_acc[
        (par_acc["_start"].dt.year > 2000) & (par_acc["_end"].dt.year > 2000)
    ]

    # C1: strict — same (unit, product, serviceType)
    c1_pairs = 0
    c1_violated_units: set = set()
    group_cols = ["auctionUnit", "auctionProduct", "serviceType"]
    available_cols = [c for c in group_cols if c in par_acc.columns]

    for key, grp in par_acc.groupby(available_cols):
        grp = grp.sort_values("_start").reset_index(drop=True)
        for i in range(len(grp) - 1):
            for j in range(i + 1, len(grp)):
                if grp.loc[j, "_start"] < grp.loc[i, "_end"] - pd.Timedelta(seconds=1):
                    c1_pairs += 1
                    c1_violated_units.add(grp.loc[i, "auctionUnit"])

    # C2: informational — same unit, different products, same window
    c2_units: set = set()
    total_units: set = set()
    if "auctionUnit" in par_acc.columns:
        for unit, grp in par_acc.groupby("auctionUnit"):
            total_units.add(unit)
            if grp["auctionProduct"].nunique() > 1:
                # check if any window has >1 product accepted
                for wstart, wgrp in grp.groupby("_start"):
                    if wgrp["auctionProduct"].nunique() > 1:
                        c2_units.add(unit)
                        break

    return {
        "tested": True,
        "C1_overlap_pairs": c1_pairs,
        "C1_violated_units": len(c1_violated_units),
        "C1_violation_rate": len(c1_violated_units) / max(1, len(total_units)),
        "C2_multi_product_units": len(c2_units),
        "C2_total_units": len(total_units),
        "C2_rate": len(c2_units) / max(1, len(total_units)),
    }


def _rule_J1(buy: pd.DataFrame) -> dict:
    """Joined buy family: all members share the same acceptance ratio."""
    if "joinedFamily" not in buy.columns:
        return {"tested": False}

    joined = buy[buy["joinedFamily"].notna()]
    if joined.empty:
        return {"tested": True, "families": 0, "unequal_families": 0, "violation_rate": 0.0}

    grp = joined.groupby("joinedFamily")["_alpha"]
    n_families = len(grp)

    def _violates(alphas: pd.Series) -> bool:
        return (alphas.max() - alphas.min()) > EPS

    family_violations = grp.apply(_violates)
    unequal = int(family_violations.sum())

    return {
        "tested": True,
        "families": n_families,
        "unequal_families": unequal,
        "violation_rate": unequal / max(1, n_families),
    }


def _volume_analysis(sell: pd.DataFrame, buy: pd.DataFrame) -> dict:
    """Per-window procurement volumes and target pattern analysis."""
    sell_exec = sell[sell["executedQuantity"].fillna(0) > EPS]
    sell_vol = sell_exec.groupby("window_key")["executedQuantity"].sum()

    if sell_vol.empty:
        return {"tested": True, "windows": 0}

    vals = sell_vol.values

    # Discreteness: how often does accepted volume land on multiples of 50 MW?
    on_50 = int(np.sum(np.abs(vals % 50) < 2))
    on_100 = int(np.sum(np.abs(vals % 100) < 2))

    # Top volume levels (rounded to nearest 50)
    rounded = (np.round(vals / 50) * 50).astype(int)
    level_counts = pd.Series(rounded).value_counts().head(10).to_dict()

    # Partial acceptance: sell orders where 0 < alpha < 1
    marginal = sell[
        (sell["_alpha"] > EPS) & (sell["_alpha"] < 1 - EPS)
    ]
    marginal_count = len(marginal)
    total_acc = int((sell["_alpha"] > EPS).sum())

    # Paradoxical acceptance on BUY side (allowed)
    pa_col = "paradoxicallyAcceptanceAllowed"
    buy_pa_allowed = 0
    buy_pa_accepted = 0
    if pa_col in buy.columns:
        buy_pa_allowed = int((buy[pa_col].astype(str).str.upper() == "TRUE").sum())
        acc_buy = buy[buy["_alpha"] > EPS]
        buy_pa_accepted = int(
            (acc_buy[pa_col].astype(str).str.upper() == "TRUE").sum()
        )

    return {
        "tested": True,
        "windows": int(len(vals)),
        "mean_mw": float(vals.mean()),
        "median_mw": float(np.median(vals)),
        "min_mw": float(vals.min()),
        "max_mw": float(vals.max()),
        "std_mw": float(vals.std()),
        "pct_on_50mw_boundary": on_50 / max(1, len(vals)),
        "pct_on_100mw_boundary": on_100 / max(1, len(vals)),
        "top_volume_levels_mw": {str(int(k)): int(v) for k, v in level_counts.items()},
        "marginal_accepted_orders": marginal_count,
        "total_accepted_orders": total_acc,
        "marginal_rate": marginal_count / max(1, total_acc),
        "buy_paradoxical_allowed": buy_pa_allowed,
        "buy_paradoxical_accepted": buy_pa_accepted,
    }


# ---------------------------------------------------------------------------
# per-auction audit
# ---------------------------------------------------------------------------

def audit_auction(aid: int) -> dict:
    buy, sell = _load(aid)

    result: dict[str, Any] = {"auction_id": aid}
    result["P1"] = _rule_P1(sell)
    result["L1"] = _rule_L1(sell)
    result["S1"] = _rule_S1(sell)
    c1c2 = _rule_C1_C2(sell)
    result["C1"] = {k: v for k, v in c1c2.items() if k.startswith("C1") or k == "tested"}
    result["C2"] = {k: v for k, v in c1c2.items() if k.startswith("C2") or k == "tested"}
    result["J1"] = _rule_J1(buy)
    result["VOL"] = _volume_analysis(sell, buy)

    return result


# ---------------------------------------------------------------------------
# batch build
# ---------------------------------------------------------------------------

def build_compliance_cache(force: bool = False) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    aids = sorted(
        int(p.stem.split("_")[-1])
        for p in NESO_DIR.glob("neso_buy_sell_*.pkl")
    )
    print(f"Auditing {len(aids)} auctions -> {CACHE_DIR}")
    for aid in aids:
        out = CACHE_DIR / f"compliance_{aid}.json"
        if out.exists() and not force:
            print(f"  {aid}: cached")
            continue
        try:
            result = audit_auction(aid)
            with open(out, "w") as f:
                json.dump(result, f, indent=2)
            P1 = result["P1"]
            L1 = result["L1"]
            C1 = result["C1"]
            C2 = result["C2"]
            print(
                f"  {aid}: P1={P1.get('paradox_rate', 0):.1%}  "
                f"L1={L1.get('unequal_families', 0)}/{L1.get('loop_families', 0)}  "
                f"C1_pairs={C1.get('C1_overlap_pairs', 0)}  "
                f"C2={C2.get('C2_multi_product_units', 0)}/{C2.get('C2_total_units', 0)}"
            )
        except Exception as e:
            import traceback
            print(f"  {aid}: ERROR - {e}")
            traceback.print_exc()


# ---------------------------------------------------------------------------
# load all cached results (for use by streamlit)
# ---------------------------------------------------------------------------

def load_all_results() -> list[dict]:
    results = []
    for p in sorted(CACHE_DIR.glob("compliance_*.json")):
        with open(p) as f:
            results.append(json.load(f))
    return results


if __name__ == "__main__":
    force = "--force" in sys.argv
    build_compliance_cache(force=force)
