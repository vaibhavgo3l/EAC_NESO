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


def prefilter_sell_pricing(sell_all: pd.DataFrame, eps: float = 1e-4) -> pd.DataFrame:
    """
    Pre-filter sell orders before the MILP using the uniform-clearing-price
    surplus criterion.  Returns sell_all with an added 'eligible_v8' boolean
    column (True = pass to MILP, False = excluded).

    Rules
    -----
    Non-looped orders
        ineligible if priceLimit > clearingPrice(window) + eps

    Looped families (loopedBasketID groups)
        total_surplus = sum((CP_window - priceLimit) * quantity) across all
        orders in the family.  If total_surplus >= 0 the family is kept in
        full (even if individual orders look unprofitable).  If < 0 the
        whole family is excluded.

    Child cascade
        If a PARENT basket is excluded, all its CHILD / SUBSTITUTABLECHILD
        orders are also excluded.
    """
    sell = sell_all.copy()

    # Build per-window clearing prices from NESO-executed orders
    neso_exec_mask = pd.to_numeric(
        sell.get("executedQuantity", pd.Series(0.0, index=sell.index)),
        errors="coerce",
    ).fillna(0.0) > 0
    clearing_prices: dict = {}
    if "clearingPrice" in sell.columns:
        clearing_prices = (
            sell.loc[neso_exec_mask]
            .dropna(subset=["clearingPrice"])
            .groupby("window_key")["clearingPrice"]
            .first()
            .to_dict()
        )

    if not clearing_prices:
        sell["eligible_v8"] = True
        return sell

    price_limit = pd.to_numeric(sell["priceLimit"], errors="coerce").fillna(0.0)
    quantity    = pd.to_numeric(sell["quantity"],   errors="coerce").fillna(0.0)
    sell_cp     = sell["window_key"].map(clearing_prices)

    # Per-order eligibility: ineligible only when CP is known AND price exceeds it
    sell["eligible_v8"] = ~(sell_cp.notna() & (price_limit > sell_cp + eps))

    # Looped families: override with family-level total surplus
    if "loopedBasketID" in sell.columns:
        per_order_surplus = (sell_cp.fillna(0.0) - price_limit) * quantity
        for lbid, grp in sell[sell["loopedBasketID"].notna()].groupby("loopedBasketID"):
            total_surplus = per_order_surplus.loc[grp.index].sum()
            sell.loc[grp.index, "eligible_v8"] = (total_surplus >= 0)

    # Child cascade: drop children of ineligible parents
    if "orderType" in sell.columns and "basketID" in sell.columns:
        ot = sell["orderType"].astype(str).str.strip().str.upper()
        bad_parent_baskets = (
            sell.loc[(ot == "PARENT") & ~sell["eligible_v8"], "basketID"]
            .dropna().unique()
        )
        if len(bad_parent_baskets):
            child_mask = (
                ot.isin(["CHILD", "SUBSTITUTABLECHILD"])
                & sell["basketID"].isin(bad_parent_baskets)
            )
            sell.loc[child_mask, "eligible_v8"] = False

    return sell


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

    # balance / volume-target per window
    sell_by_window = sell_all.groupby("window_key").indices
    buy_by_window = buy_all.groupby("window_key").indices
    all_windows = sorted(set(sell_all["window_key"].unique()) | set(buy_all["window_key"].unique()))

    for w in all_windows:
        s_idxs = sell_by_window.get(w, [])
        b_idxs = buy_by_window.get(w, [])
        if len(s_idxs) == 0:
            continue
        lhs = pulp.lpSum(alpha_s[i] * float(sell_all.loc[i, "quantity"]) for i in s_idxs)

        if len(b_idxs) == 0:
            continue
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

    # concomitant parents per (auctionUnit, auctionProduct) — v9 fix.
    # Prior versions grouped by auctionUnit alone, which blocked a provider from
    # being accepted for both DCH and DCL simultaneously.  NESO routinely accepts
    # this (~65 % of accepted units in the compliance audit).  Grouping by product
    # too means the constraint only fires when the same provider submits two
    # overlapping baskets for the *same* product — which NESO never does (C1 = 0).
    if has_order_type and "basketID" in sell_all.columns:
        parents_df = (
            sell_all[sell_all["orderType"].str.upper() == "PARENT"]
            .dropna(subset=["basketID"])
            .drop_duplicates(subset=["basketID"])
        )

        if not parents_df.empty:
            concomitant_cols = ["basketID", "auctionUnit", "deliveryStart", "deliveryEnd"]
            if "auctionProduct" in parents_df.columns:
                concomitant_cols = ["basketID", "auctionUnit", "auctionProduct", "deliveryStart", "deliveryEnd"]
            parents_df = parents_df[concomitant_cols].copy()
            parents_df["start_dt"] = pd.to_datetime(parents_df["deliveryStart"], errors="coerce")
            parents_df["end_dt"] = pd.to_datetime(parents_df["deliveryEnd"], errors="coerce")
            parents_df = parents_df.dropna(subset=["start_dt", "end_dt"])

            group_cols = ["auctionUnit", "auctionProduct"] if "auctionProduct" in parents_df.columns else ["auctionUnit"]
            for _, df_grp in parents_df.groupby(group_cols):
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
    apply_pricing_prefilter: bool = False   # v8+: pre-filter sell orders on P*(w)
    version_label: str = ""                 # override output column label (e.g. "v8", "v9")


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

    # v8+: pre-filter sell orders before MILP
    if cfg.apply_pricing_prefilter:
        sell_all = prefilter_sell_pricing(sell_all, eps=cfg.eps_exec)
        eligible_positions = sell_all.index[sell_all["eligible_v8"]].tolist()
        sell_milp = (
            sell_all.loc[eligible_positions]
            .drop(columns=["eligible_v8"], errors="ignore")
            .reset_index(drop=True)
        )
    else:
        sell_milp = sell_all
        eligible_positions = None

    prob, alpha_s, beta_b = build_welfare_milp(buy_all, sell_milp)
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
    buy_all["model_exec"] = (
        buy_all["alpha_model"]
        * pd.to_numeric(buy_all.get("quantity"), errors="coerce").fillna(0.0)
    )

    # Determine output column names from version_label, or derive from config.
    label = cfg.version_label if cfg.version_label else ("v8" if cfg.apply_pricing_prefilter else "")
    alpha_col = f"alpha_{label}" if label else "alpha_model"
    exec_col  = f"model_exec_{label}" if label else "model_exec"

    if cfg.apply_pricing_prefilter:
        # Map MILP results back to full sell_all (ineligible rows stay at 0)
        sell_all[alpha_col] = 0.0
        for milp_i, orig_pos in enumerate(eligible_positions):
            sell_all.loc[orig_pos, alpha_col] = _v(alpha_s[milp_i].varValue)
    else:
        sell_all[alpha_col] = [_v(alpha_s[i].varValue) for i in range(len(sell_all))]

    sell_all[exec_col] = (
        sell_all[alpha_col]
        * pd.to_numeric(sell_all["quantity"], errors="coerce").fillna(0.0)
    )
    sell_stats = _compute_anb_metrics(
        sell_all.rename(columns={alpha_col: "alpha_model", exec_col: "model_exec"}),
        cfg.eps_exec,
    )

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
    if cfg.apply_pricing_prefilter:
        payload["prefilter_applied"] = True
    pd.to_pickle(payload, out_file)

    return {
        "auction_id": int(auction_id),
        "status": status,
        "solve_seconds": solve_seconds,
        "cached": False,
        "sell": sell_stats,
        "buy": buy_stats,
    }


def build_v8_cache(
    neso_dir: Path = Path("neso_cache_v1"),
    v5_dir: Path = Path("model_cache_v5"),
    v8_dir: Path = Path("model_cache_v8"),
    overwrite: bool = False,
) -> None:
    """
    Re-solve every auction with the pricing pre-filter and write results to
    v8_dir.  Each v8 pickle contains all original NESO columns plus:
      sell['eligible_v8']    – True if the order was passed to the MILP
      sell['alpha_v8']       – acceptance ratio from the re-solved MILP
      sell['model_exec_v8']  – executed quantity from the re-solved MILP
      sell['alpha_model']    – v5 acceptance ratio (copied from v5 cache)
      sell['model_exec']     – v5 executed quantity (copied from v5 cache)
    The v5 columns are included so the streamlit can compare v5 vs v8 from a
    single file without loading a second cache.
    """
    v8_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(neso_dir.glob("neso_buy_sell_*.pkl"))
    if not files:
        print(f"No NESO input files found in {neso_dir}")
        return

    print(f"Building v8 cache: {len(files)} auctions  {neso_dir} -> {v8_dir}")

    cfg = RunConfig(
        cache_dir=neso_dir,
        model_cache_dir=v8_dir,
        overwrite_model_cache=overwrite,
        apply_pricing_prefilter=True,
        version_label="v8",
    )

    for path in files:
        aid = int(path.stem.split("_")[-1])
        out_path = v8_dir / f"milp_v8_solution_{aid}.pkl"

        if out_path.exists() and not overwrite:
            print(f"  {aid}: already cached - skipping")
            continue

        # Run with pre-filter; out_file inside run_one_auction uses model_cache_dir
        # which is v8_dir, but filename is milp_v3_solution_*.  Rename after.
        tmp_path = v8_dir / f"milp_v3_solution_{aid}.pkl"
        run_one_auction(aid, cfg=cfg)

        if not tmp_path.exists():
            print(f"  {aid}: solver failed - skipping")
            continue

        obj = pd.read_pickle(tmp_path)

        # Merge v5 alpha_model / model_exec into the v8 payload for comparison
        v5_path = v5_dir / f"milp_v3_solution_{aid}.pkl"
        if v5_path.exists():
            v5_obj = pd.read_pickle(v5_path)
            v5_sell: pd.DataFrame = v5_obj.get("sell_all", pd.DataFrame())
            sell_v8: pd.DataFrame = obj["sell_all"]
            if not v5_sell.empty and len(v5_sell) == len(sell_v8):
                sell_v8 = sell_v8.copy()
                sell_v8["alpha_model"] = (
                    pd.to_numeric(v5_sell["alpha_model"], errors="coerce")
                    .fillna(0.0)
                    .values
                )
                sell_v8["model_exec"] = (
                    pd.to_numeric(v5_sell["model_exec"], errors="coerce")
                    .fillna(0.0)
                    .values
                )
                obj = dict(obj)
                obj["sell_all"] = sell_v8

        # Stats
        sell = obj["sell_all"]
        eps = cfg.eps_exec
        n_eligible = int(sell["eligible_v8"].sum()) if "eligible_v8" in sell.columns else "?"
        n_v8 = int((sell.get("alpha_v8", pd.Series(0.0)) > eps).sum())
        n_v5 = int((sell.get("alpha_model", pd.Series(0.0)) > eps).sum())

        pd.to_pickle(obj, out_path)
        tmp_path.unlink(missing_ok=True)
        print(f"  {aid}: eligible={n_eligible}  v5_acc={n_v5}  v8_acc={n_v8}")


def build_v9_cache(
    neso_dir: Path = Path("neso_cache_v1"),
    v8_dir: Path = Path("model_cache_v8"),
    v9_dir: Path = Path("model_cache_v9"),
    overwrite: bool = False,
) -> None:
    """
    Re-solve every auction with the pricing pre-filter (v8) and the relaxed
    concomitant constraint (v9).  Each pickle contains all original NESO
    columns plus:
      sell['eligible_v8']    – True if the order was passed to the MILP
      sell['alpha_v9']       – acceptance ratio from the v9 re-solve
      sell['model_exec_v9']  – executed quantity from the v9 re-solve
      sell['alpha_v8']       – v8 acceptance ratio (copied for comparison)
      sell['model_exec_v8']  – v8 executed quantity (copied for comparison)
      sell['alpha_model']    – v5 acceptance ratio (copied for comparison)
      sell['model_exec']     – v5 executed quantity (copied for comparison)

    Change vs v8
    ------------
    Concomitant constraint now groups by (auctionUnit, auctionProduct),
    allowing the same provider to be accepted for DCH + DCL simultaneously.
    NESO routinely does this (~65% of accepted units); v8 blocked it entirely.
    """
    v9_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(neso_dir.glob("neso_buy_sell_*.pkl"))
    if not files:
        print(f"No NESO input files found in {neso_dir}")
        return

    print(f"Building v9 cache: {len(files)} auctions  {neso_dir} -> {v9_dir}")

    cfg = RunConfig(
        cache_dir=neso_dir,
        model_cache_dir=v9_dir,
        overwrite_model_cache=overwrite,
        apply_pricing_prefilter=True,
        version_label="v9",
    )

    for path in files:
        aid = int(path.stem.split("_")[-1])
        out_path = v9_dir / f"milp_v9_solution_{aid}.pkl"

        if out_path.exists() and not overwrite:
            print(f"  {aid}: already cached - skipping")
            continue

        tmp_path = v9_dir / f"milp_v3_solution_{aid}.pkl"
        run_one_auction(aid, cfg=cfg)

        if not tmp_path.exists():
            print(f"  {aid}: solver failed - skipping")
            continue

        obj = pd.read_pickle(tmp_path)

        # Merge v8 and v5 columns for side-by-side comparison
        for src_dir, src_file_tpl, alpha_src, exec_src in [
            (v8_dir, "milp_v8_solution_{}.pkl", "alpha_v8", "model_exec_v8"),
            (v8_dir, "milp_v8_solution_{}.pkl", "alpha_model", "model_exec"),  # v5 cols inside v8
        ]:
            src_path = src_dir / src_file_tpl.format(aid)
            if src_path.exists():
                src_obj = pd.read_pickle(src_path)
                src_sell: pd.DataFrame = src_obj.get("sell_all", pd.DataFrame())
                sell_v9: pd.DataFrame = obj["sell_all"]
                if not src_sell.empty and len(src_sell) == len(sell_v9):
                    sell_v9 = sell_v9.copy()
                    for col in [alpha_src, exec_src]:
                        if col in src_sell.columns:
                            sell_v9[col] = (
                                pd.to_numeric(src_sell[col], errors="coerce")
                                .fillna(0.0)
                                .values
                            )
                    obj = dict(obj)
                    obj["sell_all"] = sell_v9

        sell = obj["sell_all"]
        eps = cfg.eps_exec
        n_eligible = int(sell["eligible_v8"].sum()) if "eligible_v8" in sell.columns else "?"
        n_v9 = int((sell.get("alpha_v9", pd.Series(0.0)) > eps).sum())
        n_v8 = int((sell.get("alpha_v8", pd.Series(0.0)) > eps).sum())
        n_v5 = int((sell.get("alpha_model", pd.Series(0.0)) > eps).sum())

        pd.to_pickle(obj, out_path)
        tmp_path.unlink(missing_ok=True)
        print(f"  {aid}: eligible={n_eligible}  v5_acc={n_v5}  v8_acc={n_v8}  v9_acc={n_v9}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "v3"
    if mode == "v9":
        build_v9_cache()
    elif mode == "v8":
        build_v8_cache()
    else:
        cache_dir = Path("neso_cache_v1")
        model_dir = Path("model_cache_v3")
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(cache_dir.glob("neso_buy_sell_*.pkl")):
            aid = int(p.stem.split("_")[-1])
            run_one_auction(aid, cfg=RunConfig(cache_dir=cache_dir, model_cache_dir=model_dir))
