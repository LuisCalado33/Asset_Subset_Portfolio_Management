"""
Cleaning of the raw panels (cleaning.py) into the panels the model reads.

--universe pit: reads <data_root>/raw/pit/<market>/ (returns_raw.csv, close_raw.csv and
membership.csv) and writes <data_root>/pit/<market>/:
    returns.csv      clean daily total returns (Date × RIC, NaN outside the life of each
                     asset and during suspensions)
    membership.csv   daily index membership (effective date of each change × RIC, 0/1),
                     with the columns of the panel; the raw one minus the duplicated
                     periods (step 8)
It also reports what matters to the model: of the (day t, member) pairs, how many have a
complete window [t-252, t+20) before and after the cleaning.

--universe biased: reads <data_root>/raw/biased/<market>/ (returns_raw.csv, close_raw.csv
and candidates.csv), cleans every candidate and keeps those with a complete history
(`select`), and writes <data_root>/biased/<market>/returns.csv and a membership.csv with a
single row: a fixed universe. A candidate has a complete history if it has returns from
the first session of the panel to the last one (missing at most EDGE_MARGIN sessions at
either end: holidays of a single exchange) and no gap left after the cleaning (the
cleaning sets gaps shorter than 10 sessions to 0 and longer ones to NaN), and is not a
copy of another candidate (step 8). Its panel is contrasted with the point-in-time one.

Both write <data_root>/<universe>/cleaning_stats.json (what each step did) and
panel_info.json, and the details of steps 3 and 8 (and the selection) in
<data_root>/raw/<universe>/<market>/cleaning/.

Usage:
    python -m data_pipeline.clean --universe pit
    python -m data_pipeline.clean --universe biased --market us
    python -m data_pipeline.clean --universe pit --market europe --dry_run    # report only
"""
import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from .cleaning import SUSPENSION_MIN, clean_returns, load_fx
from .markets import MARKETS

FLOAT_FORMAT = "%.10g"
W, H = 252, 20            # feature window and holding period of the model (portfolio/config.py)
EDGE_MARGIN = 5           # biased: sessions that may be missing at the start or the end of a series


def read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)


def daily_membership(changes, index, columns):
    """Matrix of changes -> daily bool: member that day (each row valid until the next one)."""
    m = changes.reindex(columns=columns).fillna(0)
    return m.reindex(index, method="ffill").fillna(0).to_numpy().astype(bool)


def complete_windows(ret, member):
    """Fraction of the (t, member at t) pairs whose window [t-W, t+H) has no NaN."""
    obs = ~np.isnan(ret.to_numpy())
    cum = np.vstack([np.zeros((1, obs.shape[1]), np.int64), np.cumsum(obs, 0)])
    t = np.arange(W, len(obs) - H + 1)
    full = (cum[t + H] - cum[t - W]) == (W + H)
    el = member[t]
    return float((full & el).sum() / max(el.sum(), 1)), int(el.sum())


def longest_run(mask):
    b = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(b == 1), np.flatnonzero(b == -1)
    return int((ends - starts).max()) if len(starts) else 0


def select(ret, membership, margin=EDGE_MARGIN):
    """
    Candidates with a complete history. `ret`: clean panel of every candidate;
    `membership`: one-row matrix after step 8 (0 = a copy of another candidate). One row
    per RIC with its first and last data, the sessions without data inside, whether it is
    selected and why not.
    """
    v, n = ret.to_numpy(), len(ret)
    inside = membership.iloc[-1].reindex(ret.columns).fillna(0).astype(bool)
    rows = []
    for j, c in enumerate(ret.columns):
        obs = ~np.isnan(v[:, j])
        if not obs.any():
            rows.append({"ric": c, "selected": False, "reason": "no data"})
            continue
        i0, i1 = int(np.argmax(obs)), int(n - 1 - np.argmax(obs[::-1]))
        span = v[i0:i1 + 1, j]
        r = {"ric": c, "first_data": ret.index[i0].date(), "last_data": ret.index[i1].date(),
             "nan_inside": int(np.isnan(span).sum()), "longest_nan_run": longest_run(np.isnan(span)),
             "longest_zero_run": longest_run(span == 0)}
        reasons = []
        if i0 >= margin:
            reasons.append(f"starts on {r['first_data']}")
        if i1 < n - margin:
            reasons.append(f"ends on {r['last_data']}")
        if r["nan_inside"]:
            reasons.append(f"{r['nan_inside']} sessions without data (longest run {r['longest_nan_run']})")
        if not inside[c]:
            reasons.append("copy of another candidate (step 8)")
        r.update(selected=not reasons, reason="; ".join(reasons))
        rows.append(r)
    cols = ["ric", "selected", "reason", "first_data", "last_data", "nan_inside", "longest_nan_run", "longest_zero_run"]
    return pd.DataFrame(rows).reindex(columns=cols).set_index("ric")


def contrast_with_pit(pit_path, clean):
    """
    Differences with the clean point-in-time panel: dates only in one of the two calendars
    and, per common RIC, how many cells with data in both differ (> 1e-9). Each panel has
    its own calendar (steps 4 and 5 decide it from its assets), so in Europe a few dates
    (24 and 31 December) may differ; elsewhere the returns coincide. (None, None) if there
    is no point-in-time panel.
    """
    if not os.path.exists(pit_path):
        return None, None
    pit = read(pit_path)
    calendar = {"only_biased": [str(d.date()) for d in clean.index.difference(pit.index)],
                "only_pit": [str(d.date()) for d in pit.index.difference(clean.index)]}
    dates = clean.index.intersection(pit.index)
    cols = [c for c in clean.columns if c in pit.columns]
    a, b = clean.loc[dates, cols], pit.loc[dates, cols]
    both = a.notna() & b.notna()
    diff = (a - b).abs().where(both)
    by_ric = pd.DataFrame({"common_cells": both.sum(), "different_cells": (diff > 1e-9).sum(),
                           "max_difference": diff.max(), "missing_with_pit_data": (a.isna() & b.notna()).sum()})
    return calendar, by_ric


def clean_pit(market, root, write=True):
    raw = os.path.join(root, "raw", "pit", market)
    ret = read(os.path.join(raw, "returns_raw.csv"))
    changes = read(os.path.join(raw, "membership.csv"))
    prices = read(os.path.join(raw, "close_raw.csv")) if os.path.exists(os.path.join(raw, "close_raw.csv")) else None
    if prices is not None:
        missing = [c for c in ret.columns if c not in prices.columns]
        if missing:
            print(f"[{market}] WARNING: {len(missing)} RICs without an adjusted price (steps 2 and 3 skip them).")
    fx = load_fx(os.path.join(root, "raw", "fx_eur.csv")) if MARKETS[market].currency else None

    print(f"\n{'=' * 70}\n[{market}] {ret.shape[1]} RICs × {ret.shape[0]} days (raw)")
    before, n_pairs = complete_windows(ret, daily_membership(changes, ret.index, ret.columns))
    clean, st, detail = clean_returns(ret, market, prices=prices, fx=fx, membership=changes)
    changes = detail["membership"]
    after, _ = complete_windows(clean, daily_membership(changes, clean.index, clean.columns))
    st.update({"market": market, "member_pairs": n_pairs, "complete_windows_raw": round(before, 4),
               "complete_windows_clean": round(after, 4),
               "rics_without_price": len([c for c in ret.columns if prices is None or c not in prices]),
               "removed_dates_list": detail["removed_dates"]})
    print(f"[{market}] windows [t-{W}, t+{H}) complete among the (t, member) pairs: {before:.2%} raw -> {after:.2%} clean")
    save_details(raw, detail)
    if write:
        out = os.path.join(root, "pit", market)
        os.makedirs(out, exist_ok=True)
        clean.to_csv(os.path.join(out, "returns.csv"), float_format=FLOAT_FORMAT)
        m = changes.reindex(columns=clean.columns).fillna(0).astype("int8")
        m.index.name = "Date"
        m.to_csv(os.path.join(out, "membership.csv"))
        print(f"[{market}] -> {out} ({clean.shape[1]} RICs × {clean.shape[0]} days)")
    return st


def clean_biased(market, root, write=True):
    raw = os.path.join(root, "raw", "biased", market)
    ret = read(os.path.join(raw, "returns_raw.csv"))
    cand = pd.read_csv(os.path.join(raw, "candidates.csv"))
    prices = read(os.path.join(raw, "close_raw.csv")) if os.path.exists(os.path.join(raw, "close_raw.csv")) else None
    if prices is not None:
        missing = [c for c in ret.columns if c not in prices.columns]
        if missing:
            print(f"[{market}] WARNING: {len(missing)} RICs without an adjusted price: {missing[:10]}")
    fx = load_fx(os.path.join(root, "raw", "fx_eur.csv")) if MARKETS[market].currency else None
    # A fixed universe: every candidate is a "member" over the whole period (for step 8)
    members = pd.DataFrame(1, index=pd.DatetimeIndex([ret.index[0]], name="Date"), columns=ret.columns, dtype="int8")

    print(f"\n{'=' * 70}\n[{market}] {ret.shape[1]} of {len(cand)} candidates with returns × {ret.shape[0]} days (raw)")
    clean, st, detail = clean_returns(ret, market, prices=prices, fx=fx, membership=members)
    sel = select(clean, detail["membership"])
    no_return = [r for r in cand["ric"] if r not in sel.index]
    sel = pd.concat([sel, pd.DataFrame({"selected": False, "reason": "no data"}, index=pd.Index(no_return, name="ric"))])
    sel = sel.join(cand.set_index("ric")[["name", "first_entry"]])
    chosen = list(sel.index[sel["selected"].astype(bool)])
    reasons = (sel.loc[~sel["selected"].astype(bool), "reason"].str.split("; ").explode()
               .str.replace(r"\d{4}-\d{2}-\d{2}|\d+", "N", regex=True).value_counts())
    print(f"[{market}] complete history: {len(chosen)} of {len(cand)} candidates")
    print("    excluded by reason (an asset may have several): "
          + (", ".join(f"{m}: {n}" for m, n in reasons.items()) or "none"))

    calendar, by_ric = contrast_with_pit(os.path.join(root, "pit", market, "returns.csv"), clean)
    if calendar is not None:
        differing = by_ric[by_ric["different_cells"] > 0]
        print(f"[{market}] contrast with the point-in-time panel: dates only in the biased one "
              f"{len(calendar['only_biased'])}, only in the point-in-time one {len(calendar['only_pit'])}; "
              f"{len(differing)} RICs with different cells ({int(by_ric['different_cells'].sum())} cells) "
              f"of {len(by_ric)} common")
        st["pit_contrast"] = {**calendar, "rics_with_differences": int(len(differing)),
                              "different_cells": int(by_ric["different_cells"].sum())}
    st.update({"market": market, "candidates": int(len(cand)), "selected": len(chosen),
               "excluded_by_reason": {str(k): int(v) for k, v in reasons.items()},
               "edge_margin": EDGE_MARGIN, "suspension_min": SUSPENSION_MIN})
    details = save_details(raw, detail)
    sel.to_csv(os.path.join(details, "selection.csv"))
    if by_ric is not None:
        by_ric.to_csv(os.path.join(details, "pit_contrast.csv"))
    if write:
        out = os.path.join(root, "biased", market)
        os.makedirs(out, exist_ok=True)
        clean[chosen].to_csv(os.path.join(out, "returns.csv"), float_format=FLOAT_FORMAT)
        pd.DataFrame(1, index=pd.DatetimeIndex([clean.index[0]], name="Date"), columns=chosen, dtype="int8") \
            .to_csv(os.path.join(out, "membership.csv"))
        print(f"[{market}] -> {out} ({len(chosen)} RICs × {clean.shape[0]} days)")
    st["final_cols"] = len(chosen)
    return st


def save_details(raw, detail):
    path = os.path.join(raw, "cleaning")
    os.makedirs(path, exist_ok=True)
    detail["corporate_actions"].to_csv(os.path.join(path, "corporate_actions.csv"), index=False)
    detail["duplicates"].to_csv(os.path.join(path, "duplicate_members.csv"), index=False)
    return path


def main():
    p = argparse.ArgumentParser(description="Cleaning of the raw panels.")
    p.add_argument("--universe", choices=("pit", "biased"), required=True)
    p.add_argument("--market", default="all", help=f"all (default) or one of {', '.join(MARKETS)}.")
    p.add_argument("--data_root", default="data", help="Root of the data folder (default data).")
    p.add_argument("--dry_run", action="store_true", help="Report only: write no panel.")
    a = p.parse_args()
    markets = list(MARKETS) if a.market == "all" else [a.market]
    stats = []
    for market in markets:
        try:
            stats.append((clean_pit if a.universe == "pit" else clean_biased)(market, a.data_root, not a.dry_run))
        except (FileNotFoundError, KeyError, RuntimeError, ValueError) as e:
            print(f"[{market}] ERROR: {e}\n[{market}] not written.")
    if a.dry_run or not stats:
        return

    # Statistics and description of the panels, merged with those of the other markets
    out = os.path.join(a.data_root, a.universe)
    path = os.path.join(out, "cleaning_stats.json")
    previous = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            previous = {s["market"]: s for s in json.load(f)}
    previous.update({s["market"]: s for s in stats})
    stats = [previous[m] for m in MARKETS if m in previous]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    if a.universe == "pit":
        description = ("Daily total returns (fraction), dividends reinvested. Point-in-time universe: "
                       "membership.csv says which assets are in the index each day; each row is the effective "
                       "date of a change and holds until the next one. NaN outside the life of each asset and in "
                       "suspensions (>= 10 sessions without trading). Europe in EUR.")
        markets_info = {s["market"]: {"assets": s["final_cols"], "days": s["final_days"], "currency": s["currency"],
                                      "complete_windows": s["complete_windows_clean"]} for s in stats}
    else:
        description = ("Daily total returns (fraction), dividends reinvested. Biased universe: the members of "
                       "each index at the end of the sample with returns over the whole sample and no gap of 10 "
                       "sessions or more. membership.csv has a single row: a fixed universe. Europe in EUR.")
        markets_info = {s["market"]: {"candidates": s["candidates"], "assets": s["final_cols"],
                                      "days": s["final_days"], "currency": s["currency"]} for s in stats}
    info = {"panel_type": "daily_total_return", "universe": "point_in_time" if a.universe == "pit" else "biased",
            "description": description, "files": {"returns": "<market>/returns.csv",
                                                  "membership": "<market>/membership.csv"},
            "generated": dt.date.today().isoformat(), "markets": markets_info}
    with open(os.path.join(out, "panel_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\nStatistics -> {path}")


if __name__ == "__main__":
    main()
