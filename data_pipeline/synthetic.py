"""
Synthetic panels in the format of the clean ones (portfolio/data.py), to try the code
without market data: daily returns from a one-factor model, assets that list and delist
during the sample, and an index whose members change every year. The results on them say
nothing about the method; they only show that everything runs.

Usage:
    python -m data_pipeline.synthetic --out data/synthetic
    python run_experiments.py --data_root data --universe synthetic ...   (or train_portfolio.py --data_dir data/synthetic)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def market_panel(rng, dates, n_assets, n_members, turnover=0.05):
    """(returns, membership changes) of one synthetic market."""
    days = len(dates)
    beta = rng.uniform(0.5, 1.5, n_assets)
    vol = rng.uniform(0.01, 0.03, n_assets)
    drift = rng.normal(0.0003, 0.0003, n_assets)
    market = rng.normal(0.0003, 0.01, days)
    ret = market[:, None] * beta + drift + rng.normal(0.0, 1.0, (days, n_assets)) * vol
    # Listing and delisting: a third of the assets list late, a third delist early
    first = np.where(rng.random(n_assets) < 1 / 3, rng.integers(0, days // 2, n_assets), 0)
    last = np.where(rng.random(n_assets) < 1 / 3, rng.integers(days // 2, days, n_assets), days)
    alive = (np.arange(days)[:, None] >= first) & (np.arange(days)[:, None] < last)
    ret = np.where(alive, np.maximum(ret, -0.9), np.nan)

    # Index: members drawn among the listed assets, a few replaced every January
    rows, members = {}, set()
    for year in sorted(set(dates.year)):
        t = int(np.searchsorted(dates, pd.Timestamp(year, 1, 1)))
        listed = set(np.flatnonzero(alive[t]))
        members &= listed
        leaving = rng.choice(sorted(members), int(turnover * len(members)), replace=False) if members else []
        members -= set(leaving)
        joining = rng.permutation(sorted(listed - members))[:max(0, n_members - len(members))]
        members |= set(joining)
        rows[dates[t]] = sorted(members)
    for i in np.argsort(last, kind="stable"):       # a delisted member leaves on its last day
        if last[i] < days:
            d = dates[last[i]]
            rows[d] = [m for m in rows[max(k for k in rows if k <= d)] if m != i]
    changes = pd.DataFrame(0, index=pd.DatetimeIndex(sorted(rows), name="Date"), columns=range(n_assets), dtype="int8")
    for d in changes.index:                         # each row holds the members from its date on
        current = rows[d]
        changes.loc[d, current] = 1
    names = [f"A{i:04d}" for i in range(n_assets)]
    return (pd.DataFrame(ret, index=pd.DatetimeIndex(dates, name="Date"), columns=names),
            changes.set_axis(names, axis=1))


def main():
    p = argparse.ArgumentParser(description="Synthetic panels in the format of the clean ones.")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--markets", default="us,japan", help="Names of the synthetic markets (default us,japan).")
    p.add_argument("--assets", type=int, default=150, help="Assets per market (default 150).")
    p.add_argument("--members", type=int, default=100, help="Index members per market (default 100).")
    p.add_argument("--start", default="2001-01-02")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    dates = pd.bdate_range(a.start, a.end)
    for market in a.markets.split(","):
        ret, membership = market_panel(rng, dates, a.assets, a.members)
        os.makedirs(os.path.join(a.out, market), exist_ok=True)
        ret.to_csv(os.path.join(a.out, market, "returns.csv"), float_format="%.10g")
        membership.to_csv(os.path.join(a.out, market, "membership.csv"))
        print(f"{market}: {ret.shape[1]} assets × {ret.shape[0]} days, {len(membership)} membership changes")
    with open(os.path.join(a.out, "panel_info.json"), "w") as f:
        json.dump({"panel_type": "daily_total_return", "universe": "synthetic",
                   "description": "Synthetic panels (data_pipeline/synthetic.py): not market data."}, f, indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
