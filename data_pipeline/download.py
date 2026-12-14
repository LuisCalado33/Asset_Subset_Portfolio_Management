"""
Raw download from Refinitiv/LSEG Eikon (nothing is cleaned here), per market.

--universe pit (point-in-time):
    1) daily composition of the index (composition.py) -> constituents.csv, membership.csv
    2) daily total return (TR.TotalReturn, dividends reinvested) of every RIC that was ever
       a member, each over its range (composition.download_ranges) -> returns_raw.csv
    3) adjusted CLOSE of the same RICs and ranges, for the cleaning -> close_raw.csv
    4) coverage per year: of the members of each year, how many have a return while they
       are members (a member without data is residual survivorship bias) -> meta.json

--universe biased (the current members of the index; needs the point-in-time composition):
    1) candidates: the members on --as_of according to the point-in-time composition
       -> candidates.csv
    2) total return and CLOSE of every candidate over the whole sample (the series of the
       point-in-time cache that already cover it are copied, not requested again)
    Which candidates have a complete history is decided after the cleaning (clean.py).

Outputs in <data_root>/raw/<universe>/<market>/. Resumable: every series is cached
(_parts_ret/, _parts_price/) and a new run skips what is already there, in case the
download does not fit in the daily quota of Eikon. Eligibility is not applied here.

Usage:
    python -m data_pipeline.download --universe pit                          # every market
    python -m data_pipeline.download --universe pit --market us --max_rics 8 # quick test
    python -m data_pipeline.download --universe pit --composition_only       # the composition only
    python -m data_pipeline.download --universe pit --offline --composition_only   # from the cache
    python -m data_pipeline.download --universe biased --market us --as_of 2025-12-31

Needs Workspace/Eikon open and EIKON_APP_KEY set (see eikon_api.py), except --offline.
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

from . import composition as comp
from . import eikon_api as api
from .markets import CURRENCY_BY_SUFFIX, MARKETS, exchange_suffix

# A member that spends fewer calendar days than this in the index in a year (spin-offs
# that enter and leave on the day) does not count in the coverage of that year: it never
# has the history to be eligible, so it is not survivorship bias.
MIN_COVERAGE_DAYS = 7


def raw_dir(root, universe, market):
    return os.path.join(root, "raw", universe, market)


def wide(series, column=None):
    """{ric: Series or DataFrame} -> wide panel Date × RIC (`column` of each DataFrame if given)."""
    cols = {r: (d.iloc[:, 0] if column is None else d[column]) for r, d in series.items()
            if column is None or column in d}
    p = pd.concat(cols, axis=1, sort=True).sort_index()
    p.index.name = "Date"
    return p


def coverage(periods, panel, start=api.START_DATE, end=api.END_DATE):
    """
    Per calendar year: how many RICs were members for at least MIN_COVERAGE_DAYS days, how
    many of them are delisted today (RIC with '^') and how many have at least one return
    on the days they were members. What is missing is residual survivorship bias.
    """
    obs = panel.notna().to_numpy()
    cum = np.vstack([np.zeros((1, obs.shape[1]), np.int64), np.cumsum(obs, axis=0)])
    col = {c: j for j, c in enumerate(panel.columns)}
    stop = pd.Timestamp(end)
    ends = periods["end"].fillna(stop)
    rows = []
    for year in range(pd.Timestamp(start).year, stop.year):
        y0, y1 = pd.Timestamp(year, 1, 1), min(pd.Timestamp(year + 1, 1, 1), stop)
        sel = (periods["start"] < y1) & (ends > y0)
        days, with_data = {}, set()
        for r, s, e in zip(periods.loc[sel, "ric"], periods.loc[sel, "start"], ends[sel]):
            a, b = max(s, y0), min(e, y1)
            days[r] = days.get(r, 0) + (b - a).days
            j = col.get(r)
            if j is not None and cum[panel.index.searchsorted(b), j] > cum[panel.index.searchsorted(a), j]:
                with_data.add(r)
        members = {r for r, n in days.items() if n >= MIN_COVERAGE_DAYS}
        rows.append({"year": year, "members": len(members), "in_passing": len(days) - len(members),
                     "delisted": sum("^" in r for r in members), "with_data": len(with_data & members),
                     "coverage": round(len(with_data & members) / len(members), 4) if members else None})
    return pd.DataFrame(rows)


def exchanges_without_currency(market, rics):
    """{exchange: [RICs]} of the RICs whose exchange has no currency (only in markets that convert currency)."""
    spec = MARKETS[market]
    missing = {}
    if spec.currency:
        for r in rics:
            s = exchange_suffix(r)
            if s not in CURRENCY_BY_SUFFIX and s not in spec.foreign_suffixes:
                missing.setdefault(s, []).append(r)
    return missing


def download_prices(raw, rics, ranges, force, offline=False):
    """CLOSE of `rics` over their ranges -> close_raw.csv. Returns the number of RICs with a price."""
    tasks = [(r, *ranges[r]) for r in rics]
    if offline:
        tasks = [t for t in tasks if api.cached_part(os.path.join(raw, "_parts_price"), *t) is not None]
    parts = api.download_with_cache(tasks, os.path.join(raw, "_parts_price"),
                                    lambda r, lo, hi: api.fetch_prices(r, lo, hi), force and not offline, "prices")
    if not parts:
        return 0
    close = wide(parts, api.PRICE_FIELD)
    close.to_csv(os.path.join(raw, "close_raw.csv"), float_format="%.10g")
    return int(close.shape[1])


def download_pit(market, root, max_rics=None, force=False, force_composition=False, composition_only=False,
                 offline=False):
    raw = raw_dir(root, "pit", market)
    os.makedirs(raw, exist_ok=True)
    print(f"\n[{market}] index {MARKETS[market].index}: daily composition {api.START_DATE} .. {api.END_DATE}"
          f"{' (from the cache)' if offline else ''}")
    try:
        periods, info = comp.build_composition(market, raw, force=force_composition, offline=offline)
        warnings = comp.check_composition(market, periods)
    except RuntimeError as e:
        print(f"[{market}] ERROR: {e}\n[{market}] skipped.")
        return
    for w in warnings:
        print(f"  [{market}] WARNING: {w}")
    val = pd.DataFrame(info["validation"]).dropna(subset=["snapshot"])
    if len(val):
        print(f"  [{market}] validation against the direct snapshots that exist:")
        print("    " + val.astype({c: int for c in val.columns if c != "date"}).to_string(index=False)
              .replace("\n", "\n    "))
    membership = comp.save_composition(raw, periods)
    ranges = comp.download_ranges(periods)
    n_delisted = sum("^" in r for r in ranges)
    print(f"[{market}] union of members: {len(ranges)} RICs ({n_delisted} delisted today), {len(periods)} membership "
          f"periods, {len(membership)} change dates -> constituents.csv, membership.csv")
    missing = exchanges_without_currency(market, ranges)
    if missing:
        print(f"  [{market}] WARNING: exchanges without a currency in markets.CURRENCY_BY_SUFFIX: "
              f"{ {s: v[:3] for s, v in missing.items()} }. Add them before cleaning.")
    if composition_only:
        return

    tasks = [(r, lo, hi) for r, (lo, hi) in ranges.items()][:max_rics]
    print(f"[{market}] total return of {len(tasks)} RICs, {sum((hi - lo).days for _, lo, hi in tasks) / 365.25:,.0f} "
          f"RIC-years ({api.TOTAL_RETURN_FIELD}, chunks of {api.CHUNK_YEARS} years)")
    parts = api.download_with_cache(tasks, os.path.join(raw, "_parts_ret"),
                                    lambda r, lo, hi: api.fetch_total_return(r, lo, hi), force, "returns")
    if not parts:
        print(f"[{market}] WARNING: no RIC with total returns; no panel written.")
        return
    panel = wide(parts)
    panel.to_csv(os.path.join(raw, "returns_raw.csv"), float_format="%.10g")
    median, plausible = api.check_return_scale(panel, f"[{market}]")
    n_price = download_prices(raw, list(panel.columns), ranges, force)

    cov = coverage(periods, panel)
    print(f"[{market}] point-in-time coverage (members of each year with a return while members)"
          f"{'  [test with --max_rics: partial]' if max_rics else ''}:")
    print("    " + cov.to_string(index=False, formatters={"coverage": "{:.1%}".format}).replace("\n", "\n    "))
    meta = {"market": market, "universe": "point_in_time", "index": MARKETS[market].index,
            "chain": MARKETS[market].chain, "composition": info, "field": api.TOTAL_RETURN_FIELD,
            "returns_in_fraction": True, "start": api.START_DATE, "end": api.END_DATE, "max_rics": max_rics,
            "union": len(ranges), "union_delisted": n_delisted, "requested": len(tasks),
            "with_data": int(panel.shape[1]), "without_data": [r for r, _, _ in tasks if r not in parts],
            "with_price": n_price, "days": int(panel.shape[0]), "median_abs_return": round(median, 6),
            "plausible_scale": bool(plausible), "composition_warnings": warnings,
            "exchanges_without_currency": {s: len(v) for s, v in missing.items()},
            "coverage": cov.to_dict(orient="records"), "coverage_mean": round(float(cov["coverage"].mean()), 4)}
    with open(os.path.join(raw, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print(f"[{market}] -> {panel.shape[1]}/{len(tasks)} RICs with data × {panel.shape[0]} days, {n_price} with a "
          f"price; mean point-in-time coverage {meta['coverage_mean']:.1%} -> {raw}")


def download_biased(market, root, as_of, max_rics=None, force=False, offline=False, reuse=True):
    raw, pit_raw = raw_dir(root, "biased", market), raw_dir(root, "pit", market)
    os.makedirs(raw, exist_ok=True)
    lo, hi = pd.Timestamp(api.START_DATE), pd.Timestamp(api.END_DATE)

    # Candidates: the members on `as_of`, from the point-in-time composition
    periods = comp.load_composition(pit_raw)
    current = periods[periods["ric"].isin(comp.members_on(periods, as_of))]
    g = current.sort_values("start").groupby("ric")
    cand = pd.DataFrame({"name": g["name"].last(), "first_entry": g["start"].min()}).reset_index() \
        .sort_values(["first_entry", "ric"], kind="stable").reset_index(drop=True)
    cand.to_csv(os.path.join(raw, "candidates.csv"), index=False, date_format="%Y-%m-%d")
    rics = cand["ric"].tolist()[:max_rics]
    print(f"\n[{market}] {len(cand)} members on {as_of} ({int((cand['first_entry'] <= lo).sum())} already members "
          f"on {lo.date()}) -> candidates.csv")

    # Series of the point-in-time cache that already cover the whole sample are copied
    for folder in ("_parts_ret", "_parts_price"):
        os.makedirs(os.path.join(raw, folder), exist_ok=True)
        copied = 0
        for r in rics if reuse and not force else []:
            if api.cached_part(os.path.join(raw, folder), r, lo, hi) is None:
                path = api.cached_part(os.path.join(pit_raw, folder), r, lo, hi)
                if path is not None:
                    shutil.copy2(path, os.path.join(raw, folder, os.path.basename(path)))
                    copied += 1
        print(f"  [{market}] {folder}: {copied} series copied from the point-in-time cache")

    tasks = [(r, lo, hi) for r in rics]
    if offline:
        tasks = [t for t in tasks if api.cached_part(os.path.join(raw, "_parts_ret"), *t) is not None]
    parts = api.download_with_cache(tasks, os.path.join(raw, "_parts_ret"),
                                    lambda r, a, b: api.fetch_total_return(r, a, b), force and not offline, "returns")
    if not parts:
        print(f"[{market}] WARNING: no candidate with total returns; no panel written.")
        return
    ret = wide(parts)
    ret.to_csv(os.path.join(raw, "returns_raw.csv"), float_format="%.10g")
    median, plausible = api.check_return_scale(ret, f"[{market}]")
    n_price = download_prices(raw, list(ret.columns), {r: (lo, hi) for r in ret.columns}, force, offline)

    first = ret.apply(lambda s: s.first_valid_index())
    meta = {"market": market, "universe": "biased", "as_of": as_of, "field": api.TOTAL_RETURN_FIELD,
            "start": api.START_DATE, "end": api.END_DATE, "max_rics": max_rics, "offline": offline,
            "candidates": len(cand), "requested": len(rics), "with_return": int(ret.shape[1]),
            "without_return": [r for r in rics if r not in parts], "with_price": n_price, "days": int(ret.shape[0]),
            "first_data_by_year": {str(k): int(v) for k, v in first.dt.year.value_counts().sort_index().items()},
            "median_abs_return": round(median, 6), "plausible_scale": bool(plausible)}
    with open(os.path.join(raw, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[{market}] -> {ret.shape[1]}/{len(rics)} candidates with returns × {ret.shape[0]} days; first data "
          f"by year: {meta['first_data_by_year']} -> {raw}")


def main():
    p = argparse.ArgumentParser(description="Raw download of the panels from Refinitiv/LSEG Eikon.")
    p.add_argument("--universe", choices=("pit", "biased"), required=True)
    p.add_argument("--market", default="all", help=f"all (default) or one of {', '.join(MARKETS)}.")
    p.add_argument("--data_root", default="data", help="Root of the data folder (default data).")
    p.add_argument("--max_rics", type=int, default=None, help="At most this many RICs per market (quick test).")
    p.add_argument("--force", action="store_true", help="Ignore the cache of the series and request them again.")
    p.add_argument("--force_composition", action="store_true",
                   help="pit: request the chain, the log of changes and the snapshots again.")
    p.add_argument("--composition_only", action="store_true", help="pit: only the composition, without series.")
    p.add_argument("--offline", action="store_true",
                   help="Without Eikon: pit, the composition from its cache (with --composition_only); "
                        "biased, the panels with what is in the cache.")
    p.add_argument("--as_of", default="2025-12-31", help="biased: date of the current composition (default 2025-12-31).")
    p.add_argument("--no_reuse", action="store_true", help="biased: do not copy series from the point-in-time cache.")
    a = p.parse_args()
    if a.universe == "pit" and a.offline and not a.composition_only:
        p.error("pit: --offline only with --composition_only (the series need Eikon).")
    markets = list(MARKETS) if a.market == "all" else [a.market]
    if not a.offline:
        api.connect()
    for market in markets:
        if a.universe == "pit":
            download_pit(market, a.data_root, a.max_rics, a.force, a.force_composition, a.composition_only, a.offline)
        else:
            download_biased(market, a.data_root, a.as_of, a.max_rics, a.force, a.offline, reuse=not a.no_reuse)
    print("\nDownload finished.")


if __name__ == "__main__":
    main()
