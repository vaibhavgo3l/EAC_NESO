from pathlib import Path

import fetch_and_cache
import milp_model
import summary_stats


AUCTION_RANGE = (1200, 1399)


def _ensure_input_cache(auction_id: int, cache_dir: Path) -> bool:
    p = cache_dir / f"neso_buy_sell_{auction_id}.pkl"
    if p.exists():
        return True

    ok, out = fetch_and_cache.fetch_and_cache_one(
        auction_id,
        cfg=fetch_and_cache.FetchConfig(cache_dir=cache_dir),
        force=False,
    )
    # ok is true if the fetch succeeded; out is the directory; out.exists() is if the file exists -> all true means we have the input for the model
    return bool(ok and out and out.exists())


def _ensure_model_cache(auction_id: int, cache_dir: Path, model_dir: Path) -> bool:
    p = model_dir / f"milp_v3_solution_{auction_id}.pkl"
    if p.exists():
        return True

    milp_model.run_one_auction(
        auction_id,
        cfg=milp_model.RunConfig(cache_dir=cache_dir, model_cache_dir=model_dir),
    )
    return p.exists()


def main() -> None:
    cache_dir = Path("neso_cache_v1")
    model_dir = Path("model_cache_v5")
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cfg = fetch_and_cache.FetchConfig(cache_dir=cache_dir, timeout_s=120)
    start, end = AUCTION_RANGE
    print(f"Discovering auction IDs with data in range {start}–{end}…")
    auction_ids = fetch_and_cache.discover_auction_ids_in_range(
        start, end, timeout_s=cfg.timeout_s
    )
    print(f"Found {len(auction_ids)} auctions with data: {auction_ids}")

    for aid in auction_ids:
        print("Downloading data:")
        print(aid)
        _ensure_input_cache(aid, cache_dir)

    for aid in auction_ids:
        print("running model:")
        print(aid)
        try:
            _ensure_model_cache(aid, cache_dir, model_dir)
        except FileNotFoundError:
            continue

    summary_stats.summarize_all(
        cfg=summary_stats.SummaryConfig(
            model_cache_dir=model_dir,
            reports_dir=Path(f"reports_{model_dir.name}"),
        ),
        auction_ids=auction_ids,
        side="SELL",
        print_table=True,
    )


if __name__ == "__main__":
    main()