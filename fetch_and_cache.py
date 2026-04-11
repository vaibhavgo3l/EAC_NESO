from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

import pandas as pd
import requests

CKAN_BASE = "https://api.neso.energy/api/3/action"
DATASTORE_SEARCH = f"{CKAN_BASE}/datastore_search"
DATASTORE_SEARCH_SQL = f"{CKAN_BASE}/datastore_search_sql"

BUY_RESOURCE_ID = "1cf68f59-8eb8-4f1d-bccf-11b5a47b24e5"
SELL_RESOURCE_ID = "13b511df-d6ec-4143-afb1-0ecc6fd19810"


@dataclass(frozen=True)
class FetchConfig:
    cache_dir: Path = Path("neso_cache_v1")
    chunk_size: int = 10_000
    timeout_s: int = 60


def _request_json(url: str, *, params: dict, timeout_s: int, max_retries: int = 3) -> dict:
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout_s)
            r.raise_for_status()
            js = r.json()
            if not js.get("success", False):
                raise RuntimeError(f"CKAN request failed: {js}")
            return js
        except requests.exceptions.Timeout:
            if attempt == max_retries:
                raise
            print(f"Timeout on attempt {attempt}/{max_retries}, retrying…")
    raise RuntimeError("unreachable")


def _fetch_resource_filtered(
    resource_id: str,
    *,
    auction_id: int,
    chunk_size: int,
    timeout_s: int,
) -> pd.DataFrame:
    # pull only one auctionID
    offset = 0
    parts: List[pd.DataFrame] = []

    while True:
        params = {
            "resource_id": resource_id,
            "limit": int(chunk_size),
            "offset": int(offset),
            "filters": json.dumps({"auctionID": int(auction_id)}),
        }
        js = _request_json(DATASTORE_SEARCH, params=params, timeout_s=timeout_s)

        records = js.get("result", {}).get("records", [])
        if not records:
            break

        df = pd.DataFrame.from_records(records)
        parts.append(df)

        n = len(df)
        offset += n
        if n < chunk_size:
            break

    if not parts:
        return pd.DataFrame()

    return pd.concat(parts, ignore_index=True)


def discover_recent_auction_ids(
    *,
    target: int,
    timeout_s: int,
    page_size: int = 5000,
    max_pages: int = 50,
) -> List[int]:
    # uses BUY table to discover auctionIDs (good enough for pairing)
    out: List[int] = []
    seen = set()
    offset = 0

    for _ in range(max_pages):
        if len(out) >= target:
            break

        sql = (
            'SELECT DISTINCT "auctionID" '
            f'FROM "{BUY_RESOURCE_ID}" '
            'WHERE "auctionID" IS NOT NULL '
            'ORDER BY "auctionID" DESC '
            f"LIMIT {int(page_size)} OFFSET {int(offset)}"
        )

        js = _request_json(DATASTORE_SEARCH_SQL, params={"sql": sql}, timeout_s=timeout_s)
        recs = js.get("result", {}).get("records", [])
        if not recs:
            break

        for r in recs:
            try:
                aid = int(r.get("auctionID"))
            except Exception:
                continue
            if aid in seen:
                continue
            seen.add(aid)
            out.append(aid)
            if len(out) >= target:
                break

        offset += len(recs)
        if len(recs) < page_size:
            break

    return out[:target]


def discover_auction_ids_in_range(
    start: int,
    end: int,
    *,
    timeout_s: int,
) -> List[int]:
    """Return sorted list of auctionIDs in [start, end] that have BUY data."""
    sql = (
        'SELECT DISTINCT "auctionID" '
        f'FROM "{BUY_RESOURCE_ID}" '
        f'WHERE "auctionID" >= {int(start)} AND "auctionID" <= {int(end)} '
        'ORDER BY "auctionID" ASC'
    )
    js = _request_json(DATASTORE_SEARCH_SQL, params={"sql": sql}, timeout_s=timeout_s)
    recs = js.get("result", {}).get("records", [])
    return sorted(int(r["auctionID"]) for r in recs if r.get("auctionID") is not None)


def fetch_and_cache_one(
    auction_id: int,
    cfg: FetchConfig,
    *,
    force: bool = False,
) -> Tuple[bool, Optional[Path]]:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cfg.cache_dir / f"neso_buy_sell_{int(auction_id)}.pkl"

    if cache_file.exists() and not force:
        return True, cache_file

    try:
        buy_df = _fetch_resource_filtered(
            BUY_RESOURCE_ID,
            auction_id=auction_id,
            chunk_size=cfg.chunk_size,
            timeout_s=cfg.timeout_s,
        )
        sell_df = _fetch_resource_filtered(
            SELL_RESOURCE_ID,
            auction_id=auction_id,
            chunk_size=cfg.chunk_size,
            timeout_s=cfg.timeout_s,
        )
    except requests.exceptions.Timeout:
        print(f"Skipping auction {auction_id} — timed out after all retries.")
        return False, None

    if buy_df.empty or sell_df.empty:
        return False, None

    pd.to_pickle((buy_df, sell_df), cache_file)
    return True, cache_file


def fetch_and_cache_many(
    *,
    target_n: int = 50,
    cfg: Optional[FetchConfig] = None,
    force: bool = False,
    discovery_page_size: int = 5000,
) -> List[int]:
    cfg = cfg or FetchConfig()
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    candidates = discover_recent_auction_ids(
        target=max(target_n * 3, target_n),
        timeout_s=cfg.timeout_s,
        page_size=min(int(discovery_page_size), 5000),
    )

    cached: List[int] = []
    for aid in candidates:
        if len(cached) >= target_n:
            break
        ok, _ = fetch_and_cache_one(aid, cfg, force=force)
        if ok:
            cached.append(aid)

    return cached


if __name__ == "__main__":
    cfg = FetchConfig()
    ok, path = fetch_and_cache_one(1326, cfg, force=False)
    print(f"ok={ok} path={path}")
