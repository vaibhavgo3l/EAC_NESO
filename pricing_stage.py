"""
v6 Pricing / Surplus Stage
==========================

Post-processes the MILP volume solution (model_cache_v5) to enforce a
uniform-clearing-price surplus constraint per (product, service, window).

Mechanism
---------
In a uniform-price procurement auction, NESO sets one clearing price P*(w)
per window. Every accepted sell order must satisfy priceLimit ≤ P*(w)
(non-negative surplus at the uniform price); orders whose priceLimit exceeds
P*(w) are "paradoxically accepted" and should be rejected.

The MILP welfare objective has no such constraint – it can accept a sell order
with a high priceLimit whenever the corresponding buy-side value more than
covers it.  This produces "model-only" sell orders that are wealthfare-optimal
but would be rejected under uniform pricing.

Clearing-price source
---------------------
P*(w) is read from the `clearingPrice` column that NESO returns with each
accepted order (buy and sell sides share the same per-window price).  This is
the observed market-equilibrium price; its value is fully determined by order
submissions, not by which specific orders we accept.

A future version may *compute* P*(w) from order data alone by solving a
min-cost merit-order fill against a procurement-target constraint.

Filter algorithm
----------------
1. Map each model-accepted sell to the NESO clearing price for its window.
2. Mark it as paradoxically accepted if priceLimit > P*(w) + eps.
3. Cascade: if a PARENT is rejected, all its CHILD / SUBSTITUTABLECHILD
   orders are also rejected (alpha_child ≤ alpha_parent invariant).
4. Iterate until stable (convergence is guaranteed because P* can only fall
   or stay the same as expensive orders are removed).

Outputs
-------
New columns written into the sell / buy DataFrames:
  sell['alpha_v6']        – acceptance ratio after pricing filter
  sell['model_exec_v6']   – executed quantity after pricing filter
  buy['alpha_v6']         – identical to alpha_model (buy side unchanged)
  buy['model_exec_v6']    – identical to model_exec  (buy side unchanged)
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


EPS = 1e-4


# ---------------------------------------------------------------------------
# Core filter
# ---------------------------------------------------------------------------

def apply_pricing_filter(
    sell: pd.DataFrame,
    buy: pd.DataFrame,
    eps: float = EPS,
    max_iter: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply the uniform-clearing-price surplus filter to one auction's solution.

    Parameters
    ----------
    sell : model_cache sell DataFrame (must have columns: alpha_model,
           priceLimit, window_key, orderType, basketID, quantity,
           clearingPrice [from NESO data])
    buy  : model_cache buy DataFrame
    eps  : threshold for 'accepted' (alpha > eps)
    max_iter : safety cap on iterations

    Returns
    -------
    (sell_out, buy_out) – copies with alpha_v6 / model_exec_v6 columns added
    """
    sell = sell.copy()
    buy = buy.copy()

    # Initialise v6 acceptance from volume MILP solution
    sell["alpha_v6"] = pd.to_numeric(sell["alpha_model"], errors="coerce").clip(lower=0.0).fillna(0.0)
    buy["alpha_v6"] = pd.to_numeric(buy["alpha_model"], errors="coerce").clip(lower=0.0).fillna(0.0)

    # Build per-window clearing prices from NESO data
    # Use SELL side clearingPrice (equals BUY side clearingPrice per window).
    # Only take windows where NESO actually cleared (executedQuantity > 0).
    neso_exec_mask = pd.to_numeric(sell.get("executedQuantity", pd.Series(0.0, index=sell.index)),
                                   errors="coerce").fillna(0.0) > 0
    clearing_prices: dict[object, float] = (
        sell.loc[neso_exec_mask]
        .dropna(subset=["clearingPrice"])
        .groupby("window_key")["clearingPrice"]
        .first()
        .to_dict()
    )

    if not clearing_prices:
        # No NESO clearing data – nothing to filter
        sell["model_exec_v6"] = sell["alpha_v6"] * pd.to_numeric(sell["quantity"], errors="coerce").fillna(0.0)
        buy["model_exec_v6"] = buy["alpha_v6"] * pd.to_numeric(buy["quantity"], errors="coerce").fillna(0.0)
        return sell, buy

    # Pre-build parent → children index map for cascade
    parent_to_children: dict[object, list] = {}
    if "orderType" in sell.columns and "basketID" in sell.columns:
        ot = sell["orderType"].astype(str).str.strip().str.upper()
        basket_valid = sell.dropna(subset=["basketID"])
        for bid, df_b in basket_valid.groupby("basketID"):
            child_mask = ot.loc[df_b.index].isin(["CHILD", "SUBSTITUTABLECHILD"])
            children = df_b.index[child_mask].tolist()
            if children:
                parent_to_children[bid] = children

    qty = pd.to_numeric(sell["quantity"], errors="coerce").fillna(0.0)

    for _iter in range(max_iter):
        # Map each sell order to its window's clearing price
        sell_cp = sell["window_key"].map(clearing_prices)

        # Paradoxically accepted: model accepted + price above clearing price
        paradox = (
            (sell["alpha_v6"] > eps)
            & sell_cp.notna()
            & (pd.to_numeric(sell["priceLimit"], errors="coerce") > sell_cp + eps)
        )

        n_para = int(paradox.sum())
        if n_para == 0:
            break

        # Reject paradoxically accepted sells
        sell.loc[paradox, "alpha_v6"] = 0.0

        # Cascade: rejected parents → reject their children
        if "orderType" in sell.columns and "basketID" in sell.columns:
            ot_upper = sell["orderType"].astype(str).str.strip().str.upper()
            rejected_parent_bids = (
                sell.loc[paradox & (ot_upper == "PARENT"), "basketID"]
                .dropna()
                .unique()
            )
            for bid in rejected_parent_bids:
                child_idxs = parent_to_children.get(bid, [])
                if child_idxs:
                    sell.loc[child_idxs, "alpha_v6"] = 0.0

    sell["model_exec_v6"] = sell["alpha_v6"] * qty
    buy["model_exec_v6"] = buy["alpha_v6"] * pd.to_numeric(buy["quantity"], errors="coerce").fillna(0.0)
    return sell, buy


# ---------------------------------------------------------------------------
# Batch processor: v5 cache → v6 cache
# ---------------------------------------------------------------------------

def build_v6_cache(
    v5_dir: Path,
    v6_dir: Path,
    eps: float = EPS,
    overwrite: bool = False,
) -> None:
    """
    Post-process every v5 solution file with the pricing filter and write
    results to v6_dir.

    v6 pickle format: identical to v5 (all keys preserved) with sell_all /
    buy_all DataFrames replaced by filtered versions that include alpha_v6
    and model_exec_v6 columns.
    """
    v6_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(v5_dir.glob("milp_v3_solution_*.pkl"))
    if not files:
        print(f"No v5 files found in {v5_dir}")
        return

    print(f"Building v6 cache: {len(files)} auctions  {v5_dir} -> {v6_dir}")

    for path in files:
        aid = int(path.stem.split("_")[-1])
        out_path = v6_dir / f"milp_v6_solution_{aid}.pkl"

        if out_path.exists() and not overwrite:
            print(f"  {aid}: already cached – skipping")
            continue

        obj = pd.read_pickle(path)
        sell_v5: pd.DataFrame = obj["sell_all"]
        buy_v5: pd.DataFrame = obj["buy_all"]

        sell_v6, buy_v6 = apply_pricing_filter(sell_v5, buy_v5, eps=eps)

        # Stats for progress output
        n_v5 = int((sell_v5["alpha_model"] > eps).sum())
        n_v6 = int((sell_v6["alpha_v6"] > eps).sum())
        removed = n_v5 - n_v6

        payload = dict(obj)
        payload["sell_all"] = sell_v6
        payload["buy_all"] = buy_v6
        payload["v6_pricing_applied"] = True

        pd.to_pickle(payload, out_path)
        print(f"  {aid}: {n_v5} -> {n_v6} accepted  ({removed} removed by pricing filter)")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    build_v6_cache(
        v5_dir=Path("model_cache_v5"),
        v6_dir=Path("model_cache_v6"),
    )
