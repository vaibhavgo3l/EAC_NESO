from __future__ import annotations # Delay evaluation of type hints

import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd
import pulp


def build_window_key(df: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    return list(
        zip(
            df["auctionProduct"].astype(str),
            df["serviceType"].astype(str),
            df["deliveryStart"].astype(str),
            df["deliveryEnd"].astype(str),
        )
    )


def deduplicate_sell_exact(sell_all: pd.DataFrame) -> pd.DataFrame:
    if sell_all.empty:
        return sell_all

    cols = [c for c in sell_all.columns if not str(c).startswith("_")]
    if not cols:
        return sell_all

    dup = sell_all.duplicated(subset=cols, keep="first")
    return sell_all.loc[~dup].copy()


def load_cached_buy_sell(cache_file: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    obj = pd.read_pickle(cache_file)

    if isinstance(obj, (tuple, list)) and len(obj) >= 2:
        buy_all, sell_all = obj[0], obj[1]
    elif isinstance(obj, dict):
        buy_all = obj.get("buy_all") or obj.get("BUY") or obj.get("buy")
        sell_all = obj.get("sell_all") or obj.get("SELL") or obj.get("sell")
    else:
        raise RuntimeError(f"Unsupported cache format: {cache_file}")

    if not isinstance(buy_all, pd.DataFrame) or not isinstance(sell_all, pd.DataFrame):
        raise RuntimeError(f"Cache missing BUY/SELL frames: {cache_file}")
    if buy_all.empty or sell_all.empty:
        raise RuntimeError(f"BUY/SELL empty in cache: {cache_file}")

    return buy_all.copy(), sell_all.copy()


def prepare_data_from_cache(
    buy_all: pd.DataFrame, sell_all: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # types
    for col in ["quantity", "price", "executedQuantity", "acceptanceRatio", "joinedFamily", "substitutabilityFamily"]:
        if col in buy_all.columns:
            buy_all[col] = pd.to_numeric(buy_all[col], errors="coerce")

    for col in ["quantity", "priceLimit", "executedQuantity", "acceptanceRatio", "basketID", "loopedBasketID"]:
        if col in sell_all.columns:
            sell_all[col] = pd.to_numeric(sell_all[col], errors="coerce")

    # keep same behaviour: remove NaN quantity/priceLimit on SELL
    sell_all = sell_all.dropna(subset=["quantity", "priceLimit"]).reset_index(drop=True)

    # strict duplicate removal
    sell_all = deduplicate_sell_exact(sell_all).reset_index(drop=True)

    buy_all["window_key"] = build_window_key(buy_all)
    sell_all["window_key"] = build_window_key(sell_all)

    return buy_all, sell_all


def build_welfare_milp(
    buy_all: pd.DataFrame,
    sell_all: pd.DataFrame,
) -> Tuple[pulp.LpProblem, Dict[int, pulp.LpVariable], Dict[int, pulp.LpVariable]]:
    prob = pulp.LpProblem("EAC_Welfare_v3", pulp.LpMaximize)

    n_sell = len(sell_all)
    n_buy = len(buy_all)

    has_order_type = "orderType" in sell_all.columns

    alpha_s: Dict[int, pulp.LpVariable] = {}
    for i in range(n_sell):
        cat = "Continuous"
        if has_order_type:
            ot = str(sell_all.loc[i, "orderType"]).upper()
            if ot == "PARENT":
                cat = "Binary"
        alpha_s[i] = pulp.LpVariable(f"alpha_s_{i}", lowBound=0, upBound=1, cat=cat)

    beta_b: Dict[int, pulp.LpVariable] = {
        j: pulp.LpVariable(f"beta_b_{j}", lowBound=0, upBound=1, cat="Continuous")
        for j in range(n_buy)
    }

    # joinedFamily => equal acceptance within the family
    if "joinedFamily" in buy_all.columns:
        jf = buy_all["joinedFamily"].dropna()
        if not jf.empty:
            fams = sorted({str(x) for x in jf.unique().tolist()})
            gamma = pulp.LpVariable.dicts("gamma_joined", fams, lowBound=0, upBound=1, cat="Continuous")
            for fam_val, df_fam in buy_all.dropna(subset=["joinedFamily"]).groupby("joinedFamily"):
                key = str(fam_val)
                for j in df_fam.index.tolist():
                    prob += (beta_b[j] == gamma[key]), f"buy_joined_{key}_{j}"

    # substitutabilityFamily => sum <= 1
    if "substitutabilityFamily" in buy_all.columns:
        sf = buy_all["substitutabilityFamily"].dropna()
        if not sf.empty:
            for fam_val, df_fam in buy_all.dropna(subset=["substitutabilityFamily"]).groupby("substitutabilityFamily"):
                idxs = df_fam.index.tolist()
                if len(idxs) > 1:
                    prob += (pulp.lpSum(beta_b[j] for j in idxs) <= 1.0), f"buy_subst_{str(fam_val)}"

    # balance per window
    sell_by_window = sell_all.groupby("window_key").indices
    buy_by_window = buy_all.groupby("window_key").indices
    all_windows = sorted(set(sell_all["window_key"].unique()) | set(buy_all["window_key"].unique()))

    for w in all_windows:
        s_idxs = sell_by_window.get(w, [])
        b_idxs = buy_by_window.get(w, [])
        if len(s_idxs) == 0 or len(b_idxs) == 0:
            continue
        lhs = pulp.lpSum(alpha_s[i] * float(sell_all.loc[i, "quantity"]) for i in s_idxs)
        rhs = pulp.lpSum(beta_b[j] * float(buy_all.loc[j, "quantity"]) for j in b_idxs)
        prob += (lhs == rhs), f"balance_{w}"

    # SELL structure: parent/child
    parent_idx_by_basket: Dict[object, int] = {}
    if has_order_type and "basketID" in sell_all.columns:
        for bid, df_b in sell_all.groupby("basketID"):
            if pd.isna(bid):
                continue
            parents = df_b[df_b["orderType"].str.upper() == "PARENT"].index.tolist()
            if parents:
                parent_idx_by_basket[bid] = parents[0]

        for bid, df_b in sell_all.groupby("basketID"):
            if pd.isna(bid):
                continue
            p_idx = parent_idx_by_basket.get(bid)
            if p_idx is None:
                continue
            childs = df_b[df_b["orderType"].str.upper() == "CHILD"].index.tolist()
            for c in childs:
                prob += alpha_s[c] <= alpha_s[p_idx]

        # substitutable children within each basket: sum of acceptance ratios <= 1
        for bid, df_b in sell_all.groupby("basketID"):
            if pd.isna(bid):
                continue
            subst = df_b[df_b["orderType"].str.upper().str.replace(" ", "") == "SUBSTITUTABLECHILD"].index.tolist()
            if len(subst) > 1:
                prob += pulp.lpSum(alpha_s[i] for i in subst) <= 1.0, f"sell_subst_{bid}"

    # looped baskets => equal parent acceptance
    if "loopedBasketID" in sell_all.columns and "basketID" in sell_all.columns:
        baskets_with_parent = parent_idx_by_basket
        for loop_id, df_loop in sell_all.groupby("loopedBasketID"):
            if pd.isna(loop_id):
                continue
            bids = [b for b in df_loop["basketID"].dropna().unique().tolist() if b in baskets_with_parent]
            if len(bids) <= 1:
                continue
            ref_bid = bids[0]
            ref_var = alpha_s[baskets_with_parent[ref_bid]]
            for bid in bids[1:]:
                prob += alpha_s[baskets_with_parent[bid]] == ref_var

    # concomitant parents per auctionUnit (sweep-line)
    if has_order_type and "basketID" in sell_all.columns:
        parents_df = (
            sell_all[sell_all["orderType"].str.upper() == "PARENT"]
            .dropna(subset=["basketID"])
            .drop_duplicates(subset=["basketID"])
        )

        if not parents_df.empty:
            parents_df = parents_df[["basketID", "auctionUnit", "deliveryStart", "deliveryEnd"]].copy()
            parents_df["start_dt"] = pd.to_datetime(parents_df["deliveryStart"], errors="coerce")
            parents_df["end_dt"] = pd.to_datetime(parents_df["deliveryEnd"], errors="coerce")
            parents_df = parents_df.dropna(subset=["start_dt", "end_dt"])

            for _, df_grp in parents_df.groupby("auctionUnit"):
                if len(df_grp) <= 1:
                    continue
                df_grp = df_grp.sort_values("start_dt").reset_index(drop=True)
                active: list[tuple[pd.Timestamp, object]] = []
                for _, row in df_grp.iterrows():
                    s = row["start_dt"]
                    e = row["end_dt"]
                    bid = row["basketID"]

                    active = [(ae, abid) for (ae, abid) in active if ae > s]
                    overlap = [abid for (ae, abid) in active] + [bid]

                    if len(overlap) > 1:
                        idxs = [parent_idx_by_basket.get(ob) for ob in overlap]
                        idxs = [i for i in idxs if i is not None]
                        if len(idxs) > 1:
                            prob += pulp.lpSum(alpha_s[i] for i in idxs) <= 1.0

                    active.append((e, bid))

    # objective
    welfare_terms = []
    for j in range(n_buy):
        q = float(buy_all.loc[j, "quantity"])
        p = float(buy_all.loc[j, "price"])
        welfare_terms.append(p * q * beta_b[j])

    for i in range(n_sell):
        q = float(sell_all.loc[i, "quantity"])
        p = float(sell_all.loc[i, "priceLimit"])
        welfare_terms.append(-p * q * alpha_s[i])

    prob += pulp.lpSum(welfare_terms), "Total_Welfare"
    return prob, alpha_s, beta_b


def get_solver():
    # prefer python highs
    try:
        import highspy
        print("Using HiGHS")

        return pulp.HiGHS(msg=False, threads=8)
    except Exception:
        print("HiGHS not available")
        pass

    highs_path = shutil.which("highs")
    if highs_path:
        return pulp.HiGHS_CMD(path=highs_path, msg=False, threads=8)

    return pulp.PULP_CBC_CMD(msg=False)


@dataclass(frozen=True)
class RunConfig:
    cache_dir: Path = Path("neso_cache_v1")
    model_cache_dir: Path = Path("model_cache_v3")
    eps_exec: float = 1e-4
    overwrite_model_cache: bool = False


def _compute_anb_metrics(df: pd.DataFrame, eps_exec: float) -> Dict[str, Any]:
    if "executedQuantity" in df.columns:
        neso_exec = pd.to_numeric(df["executedQuantity"], errors="coerce").fillna(0.0) > 0
        neso_qty = pd.to_numeric(df["executedQuantity"], errors="coerce").fillna(0.0)
    else:
        neso_exec = pd.Series(False, index=df.index)
        neso_qty = pd.Series(0.0, index=df.index)

    if "model_exec" in df.columns:
        model_qty = pd.to_numeric(df["model_exec"], errors="coerce").fillna(0.0)
        model_exec = model_qty > eps_exec
    else:
        model_qty = pd.Series(0.0, index=df.index)
        model_exec = pd.Series(False, index=df.index)

    both = neso_exec & model_exec

    out: Dict[str, Any] = {
        "neso_executed_orders": int(neso_exec.sum()),
        "model_executed_orders": int(model_exec.sum()),
        "both_executed_orders": int(both.sum()),
        "neso_only_orders": int((neso_exec & ~model_exec).sum()),
        "model_only_orders": int((~neso_exec & model_exec).sum()),
    }

    if "quantity" in df.columns:
        out.update(
            {
                "neso_executed_qty": float(neso_qty.sum()),
                "model_executed_qty": float(model_qty.sum()),
                "both_executed_qty_proxy": float(model_qty[both].sum()),
                "neso_only_qty": float(neso_qty[neso_exec & ~model_exec].sum()),
                "model_only_qty": float(model_qty[~neso_exec & model_exec].sum()),
            }
        )

    return out


def run_one_auction(auction_id: int, cfg: Optional[RunConfig] = None) -> Dict[str, Any]:
    cfg = cfg or RunConfig()
    cfg.model_cache_dir.mkdir(parents=True, exist_ok=True)

    in_file = cfg.cache_dir / f"neso_buy_sell_{int(auction_id)}.pkl"
    out_file = cfg.model_cache_dir / f"milp_v3_solution_{int(auction_id)}.pkl"

    if not in_file.exists():
        raise FileNotFoundError(f"Missing input cache: {in_file}")

    if out_file.exists() and not cfg.overwrite_model_cache:
        obj = pd.read_pickle(out_file)
        buy_all = obj.get("buy_all")
        sell_all = obj.get("sell_all")
        stats = {
            "auction_id": int(auction_id),
            "status": obj.get("solver_status", "CACHED"),
            "solve_seconds": obj.get("solve_seconds"),
            "cached": True,
        }
        if isinstance(sell_all, pd.DataFrame):
            stats["sell"] = _compute_anb_metrics(sell_all, cfg.eps_exec)
        if isinstance(buy_all, pd.DataFrame):
            stats["buy"] = _compute_anb_metrics(buy_all, cfg.eps_exec)
        return stats

    buy_all, sell_all = load_cached_buy_sell(in_file)
    buy_all, sell_all = prepare_data_from_cache(buy_all, sell_all)

    prob, alpha_s, beta_b = build_welfare_milp(buy_all, sell_all)
    solver = get_solver()

    t0 = time.time()
    stop = threading.Event()

    def _hb():
        while not stop.wait(5.0):
            pass

    th = threading.Thread(target=_hb, daemon=True)
    th.start()
    try:
        code = prob.solve(solver)
    finally:
        stop.set()

    solve_seconds = float(time.time() - t0)
    status = pulp.LpStatus.get(code, str(code))

    def _v(v) -> float:
        return 0.0 if v is None else float(v)

    buy_all = buy_all.copy()
    sell_all = sell_all.copy()

    buy_all["alpha_model"] = [_v(beta_b[j].varValue) for j in range(len(buy_all))]
    sell_all["alpha_model"] = [_v(alpha_s[i].varValue) for i in range(len(sell_all))]

    buy_all["model_exec"] = buy_all["alpha_model"] * pd.to_numeric(buy_all.get("quantity"), errors="coerce").fillna(0.0)
    sell_all["model_exec"] = sell_all["alpha_model"] * pd.to_numeric(sell_all.get("quantity"), errors="coerce").fillna(0.0)

    sell_stats = _compute_anb_metrics(sell_all, cfg.eps_exec)
    buy_stats = _compute_anb_metrics(buy_all, cfg.eps_exec)

    payload = {
        "auction_id": int(auction_id),
        "solver_status": status,
        "solve_seconds": solve_seconds,
        "sell_all": sell_all,
        "buy_all": buy_all,
        "sell_stats": sell_stats,
        "buy_stats": buy_stats,
    }
    pd.to_pickle(payload, out_file)

    return {
        "auction_id": int(auction_id),
        "status": status,
        "solve_seconds": solve_seconds,
        "cached": False,
        "sell": sell_stats,
        "buy": buy_stats,
    }


if __name__ == "__main__":
    cache_dir = Path("neso_cache_v1")
    model_dir = Path("model_cache_v3")
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(cache_dir.glob("neso_buy_sell_*.pkl")):
        aid = int(p.stem.split("_")[-1])
        run_one_auction(aid, cfg=RunConfig(cache_dir=cache_dir, model_cache_dir=model_dir))
