"""
Backtests a trained model of paper/paper_data/models/ (written by export_results.py) on
the test year of each walk-forward block, in any market with panels in --data_dir. No
training: every (seed, block) uses the weights and the feature scale it was trained with,
at the λ and number of epochs chosen in validation.

The ensemble groups are drawn with the seed of the model, as in train_portfolio.py, so on
the panels of the paper the daily returns are exactly those of the paper. On other data
it applies the model as it is, as in the transfer of Experiment 2.

Usage:
    python evaluate_pretrained.py --model paper/paper_data/models/pit_us_model.pt \\
        --data_dir data/pit --markets japan --blocks 5-19 --out_dir results/pit/pretrained

Outputs in out_dir/<market>/, as those of train_portfolio.py: results_*.json, traj_*.csv
and holdings_*.csv per (seed, block).
"""
import argparse
import os
import time

import torch

from portfolio import config
from portfolio.backtest import ensemble_backtest
from portfolio.data import list_markets, load_market, panel_universe, resolve_markets, walk_forward_anchor, walk_forward_split
from portfolio.features import FeatureScale
from portfolio.models import build_model, n_parameters
from run_experiments import int_range
from train_portfolio import print_summary, write_market_outputs


def parse_args():
    p = argparse.ArgumentParser(description="Backtest a published trained model on the panels of --data_dir.")
    p.add_argument("--model", required=True, help="A file of paper/paper_data/models/.")
    p.add_argument("--data_dir", default="data/pit", help="Clean panels (default data/pit).")
    p.add_argument("--markets", default="all", help="'all' or a comma-separated list of the markets of --data_dir.")
    p.add_argument("--blocks", type=int_range, default=list(config.TEST_BLOCKS),
                   help="Walk-forward blocks, e.g. 5-19 (default: the test blocks).")
    p.add_argument("--seeds", type=int_range, default=None, help="Seeds (default: every seed in the file).")
    p.add_argument("--eval_samples", type=int, default=config.EVAL_SAMPLES,
                   help="Groups per rebalance in the ensemble (lower it only for quick tests).")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    saved = torch.load(args.model, weights_only=True)
    runs = [r for r in saved["runs"] if r["block_id"] in args.blocks and (args.seeds is None or r["seed"] in args.seeds)]
    if not runs:
        raise SystemExit(f"No (seed, block) of {args.model} among blocks {args.blocks} and seeds {args.seeds}.")
    markets = resolve_markets(args.markets, list_markets(args.data_dir))
    anchor = walk_forward_anchor(args.data_dir)
    lam, epochs, arch = saved["risk_aversion"], saved["epochs"], saved["arch"]
    steps_per_epoch = config.SAMPLES_PER_EPOCH // config.BATCH_SIZE
    print(f"{os.path.basename(args.model)}: {arch} trained in {'+'.join(saved['train_markets'])}, "
          f"lambda = {lam:g}, {epochs} epochs | {len(runs)} (seed, block) | markets {', '.join(markets)}")

    for market in markets:
        panel = load_market(args.data_dir, market)
        for r in runs:
            t0 = time.time()
            model = build_model(arch)
            model.load_state_dict(r["state_dict"])
            scale = FeatureScale.from_dict(r["scale"])
            split = walk_forward_split(panel, r["block_id"], anchor)[1]
            result = ensemble_backtest([model], scale, split, r["seed"], eval_samples=args.eval_samples)
            tag = f"{arch}_seed{r['seed']}_block{r['block_id']}"
            info = {"arch": arch, "seed": r["seed"], "eval_seed": r["seed"], "block_id": r["block_id"],
                    "train_markets": saved["train_markets"], "universe": panel_universe(args.data_dir),
                    "n_parameters": n_parameters(model), "eval_samples": args.eval_samples,
                    "pretrained": os.path.basename(args.model)}
            write_market_outputs(os.path.join(args.out_dir, market), tag, market, split, [(lam, epochs)], result,
                                 info, steps_per_epoch)
            print(f"seed {r['seed']}, block {r['block_id']} ({split.dates[config.WINDOW].year})", end=" | ")
            print_summary(market, [(lam, epochs)], result, time.time() - t0)


if __name__ == "__main__":
    main()
