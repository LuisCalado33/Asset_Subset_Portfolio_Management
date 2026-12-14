"""
Backtests the benchmark portfolios (portfolio/baselines.py) on the test year of one
walk-forward block of one market, with the universe, dates, holding periods and costs of
the model backtest. They are deterministic: one run per market and block. The universe
is the one of the panels in --data_dir (data/pit or data/biased).

Usage:
    python benchmarks.py --market us --block_id 5 --data_dir data/pit --out_dir results/pit/benchmarks

Outputs in out_dir/<market>/:
    benchmarks_block<b>.json       metrics and mean number of holdings per benchmark,
                                   optimizer statuses and Ledoit-Wolf shrinkage intensity
                                   per rebalance
    benchmarks_traj_block<b>.csv   daily net and gross returns (long format)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from portfolio import config
from portfolio.baselines import BENCHMARKS, benchmark_backtest
from portfolio.data import load_market, panel_universe, walk_forward_anchor, walk_forward_split


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark portfolios of one market and block.")
    p.add_argument("--market", type=str, required=True, help="A market of --data_dir (us, japan, canada, europe).")
    p.add_argument("--block_id", type=int, required=True,
                   help=f"Walk-forward block, 0..{config.N_BLOCKS - 1} (block 0 tests 2006).")
    p.add_argument("--data_dir", type=str, default="data/pit",
                   help="Clean panels of one universe: data/pit or data/biased.")
    p.add_argument("--out_dir", type=str, default="results/pit/benchmarks")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.join(args.out_dir, args.market)
    os.makedirs(out_dir, exist_ok=True)

    anchor = walk_forward_anchor(args.data_dir)
    _, split = walk_forward_split(load_market(args.data_dir, args.market), args.block_id, anchor)
    results, statuses, universe, shrinkages = benchmark_backtest(split)

    n_days = len(results["ew"]["daily"])
    dates = split.dates[config.WINDOW:config.WINDOW + n_days]
    traj = pd.concat([pd.DataFrame({"date": dates, "strategy": name,
                                    "ret": results[name]["daily"],
                                    "ret_gross": results[name]["daily_gross"]})
                      for name in BENCHMARKS])
    traj.to_csv(os.path.join(out_dir, f"benchmarks_traj_block{args.block_id}.csv"), index=False)

    summary = {"market": args.market, "block_id": args.block_id,
               "universe": panel_universe(args.data_dir),
               "test_start": str(dates[0].date()), "test_end": str(dates[-1].date()),
               "transaction_cost": config.TRANSACTION_COST, "portfolio_size": config.PORTFOLIO_SIZE,
               "universe_sizes": universe, "lw_shrinkage": shrinkages, "optimizer_status": statuses,
               "benchmarks": {name: {**{k: v for k, v in res.items()
                                        if k not in ("daily", "daily_gross", "holdings")},
                                     "avg_holdings": float(np.mean([len(h[1]) for h in res["holdings"]]))}
                              for name, res in results.items()}}
    with open(os.path.join(out_dir, f"benchmarks_block{args.block_id}.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"Benchmarks {args.market}, block {args.block_id} ({dates[0].year}) | "
          f"{np.mean(universe):.0f} eligible assets per rebalance | "
          f"Ledoit-Wolf intensity {np.mean(shrinkages):.3f}")
    print("  net Sharpe: " + " | ".join(f"{name} {results[name]['sharpe']:.3f}" for name in BENCHMARKS))
    print(f"  optimizers: minvar {statuses['minvar']} | maxsharpe {statuses['maxsharpe']}")


if __name__ == "__main__":
    main()
