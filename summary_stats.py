# summary_stats.py
# Purpose: Read cached model outputs and generate summary metrics.
# IMPORTANT: recomputes metrics from scratch each run (does NOT use cached sell_stats/buy_stats).

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd


@dataclass(frozen=True)
class SummaryConfig:
    model_cache_dir: Path = Path("model_cache_v3")
    reports_dir: Path = Path("reports")
    eps_exec: float = 1e-4


def _compute_metrics_for_df(df: pd.DataFrame, eps_exec: float) -> Dict[str, Any]:
    """
    Order-level An∩B metrics + quantity-weighted metrics (fresh each run).
    NESO executed flag: executedQuantity > 0 (if column exists)
    MODEL executed flag: model_exec > eps_exec (if column exists)
    """
    total_orders = int(len(df))  # NEW

    # NESO side
    if "executedQuantity" in df.columns:
        neso_qty = pd.to_numeric(df["executedQuantity"], errors="coerce").fillna(0.0)
        neso_exec = neso_qty > 0
    else:
        neso_qty = pd.Series(0.0, index=df.index)
        neso_exec = pd.Series(False, index=df.index)

    # MODEL side
    if "model_exec" in df.columns:
        model_qty = pd.to_numeric(df["model_exec"], errors="coerce").fillna(0.0)
        model_exec = model_qty > eps_exec
    else:
        model_qty = pd.Series(0.0, index=df.index)
        model_exec = pd.Series(False, index=df.index)

    both = neso_exec & model_exec
    neso_only = neso_exec & ~model_exec
    model_only = ~neso_exec & model_exec

    neso_ex_orders = int(neso_exec.sum())
    model_ex_orders = int(model_exec.sum())
    both_ex_orders = int(both.sum())

    neither_orders = total_orders - (neso_ex_orders + model_ex_orders - both_ex_orders)  # NEW

    return {
        # order counts
        "total_orders": total_orders,               # NEW
        "neither_executed_orders": neither_orders,  # NEW

        "neso_executed_orders": neso_ex_orders,
        "model_executed_orders": model_ex_orders,
        "both_executed_orders": both_ex_orders,
        "neso_only_orders": int(neso_only.sum()),
        "model_only_orders": int(model_only.sum()),

        # quantity-weighted (if either is missing, these become 0)
        "neso_executed_qty": float(neso_qty.sum()),
        "model_executed_qty": float(model_qty.sum()),
        # proxy: model quantity on BOTH-executed set
        "both_executed_qty_proxy": float(model_qty[both].sum()),
        "neso_only_qty": float(neso_qty[neso_only].sum()),
        "model_only_qty": float(model_qty[model_only].sum()),
    }


def summarize_all(
    cfg: Optional[SummaryConfig] = None,
    auction_ids: Optional[List[int]] = None,
    side: str = "SELL",
    print_table: bool = True,
) -> pd.DataFrame:
    """
    Build a per-auction execution comparison table (default SELL).
    Designed for multiple auctions; if auction_ids is provided, filters to those.
    """
    cfg = cfg or SummaryConfig()
    cfg.reports_dir.mkdir(exist_ok=True, parents=True)

    side = side.upper()
    assert side in {"SELL", "BUY"}, "side must be 'SELL' or 'BUY'"

    model_files = sorted(cfg.model_cache_dir.glob("milp_v3_solution_*.pkl"))
    print(f"[SUMMARY] Found {len(model_files)} model cache files in {cfg.model_cache_dir}")

    rows: List[Dict[str, Any]] = []

    for pkl_path in model_files:
        obj = pd.read_pickle(pkl_path)
        auction_id = obj.get("auction_id")

        if auction_ids is not None and int(auction_id) not in set(map(int, auction_ids)):
            continue

        df_side = obj.get("sell_all") if side == "SELL" else obj.get("buy_all")
        if not isinstance(df_side, pd.DataFrame) or df_side.empty:
            continue

        m = _compute_metrics_for_df(df_side, cfg.eps_exec)

        both = m["both_executed_orders"]
        neso = m["neso_executed_orders"]
        model = m["model_executed_orders"]

        rows.append({
            "auction_id": int(auction_id),
            "Total orders": m["total_orders"],
            "Executed by NEITHER": m["neither_executed_orders"],
            "NESO executed orders": neso,
            "MODEL executed orders": model,
            "Orders executed in BOTH": both,
            "NESO-only executions": m["neso_only_orders"],
            "MODEL-only executions": m["model_only_orders"],
            "Model recall (AnB/NESO)": (both / neso) if neso else 0.0,
            "Model precision (AnB/MODEL)": (both / model) if model else 0.0,
        })

    table = pd.DataFrame(rows).sort_values("auction_id").set_index("auction_id")

    # Save a clean table CSV (this is what you’ll want for batch runs)
    out_csv = cfg.reports_dir / f"summary_table_{side}.csv"
    table.to_csv(out_csv)
    print(f"[SUMMARY] Wrote: {out_csv}")

    if print_table:
        print(f"\n[SUMMARY] {side} execution comparison table:")
        if table.empty:
            print("(empty) - no matching auctions found in model_cache_dir")
        else:
            print(table.to_string())

    return table

if __name__ == "__main__":
    from pathlib import Path

    cfg = SummaryConfig(model_cache_dir=Path("model_cache_v3"))
    print("[summary_stats __main__] Summarizing all model caches ...")

    # default side="SELL" if that’s what your summarize_all uses
    summarize_all(cfg=cfg, auction_ids=None, side="SELL", print_table=True)
