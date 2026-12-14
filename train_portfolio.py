"""
Trains the portfolio network for one walk-forward block and backtests it on the test
year of that block, in every test market.

Several risk aversions λ and epoch counts can be given at once. The models of all the λ
are trained together, on the same batches and from the same initial weights, and each
one is evaluated at the end of every requested epoch count, all on the same evaluation
groups. A run with a single λ and a single epoch count gives exactly the model of that
point of the grid. The experiments run every block on the whole grid; the λ and epochs
of each model are chosen afterwards on the validation blocks (export_results.py) and kept
for every test block.

With --probe_epochs (architecture ablation of Experiment 1), the equivariance error of
the model of every λ (portfolio/equivariance.py) is also measured at those epochs (0: the
initial weights), on fixed probe groups of the training period and of the test year of
the block. The probe epochs only add checkpoints: the models do not change.

The universe is the one of the panels in --data_dir: data/pit (point-in-time, the
default) or data/biased (current index members with a complete history).

Usage:
    python train_portfolio.py --block_id 5 --seed 111 --train_markets us --test_markets all \\
        --risk_aversion 0,0.1,1,10,100 --epochs 10,25,50,100,200,400,800,1600 \\
        --data_dir data/pit --out_dir results/pit/us_model

Outputs in out_dir (the per-run files are named <kind>_<arch>_seed<s>_block<b>):
    run_config.json                   settings shared by every run of the directory
    scales/scale_block<b>.json        feature scale of the block
    history/history_*.csv             training curves, per epoch and λ
    models/models_*.pt                weights at every checkpoint
    <market>/results_*.json           metrics of every (λ, epochs)
    <market>/traj_*.csv               daily net and gross returns
    <market>/holdings_*.csv           portfolio of every rebalance
    equivariance/equivariance_*.csv   with --probe_epochs: error per probe epoch, λ and probe period
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from portfolio import config
from portfolio.backtest import ensemble_backtest
from portfolio.data import (list_markets, load_market, panel_universe, resolve_markets,
                            walk_forward_anchor, walk_forward_split)
from portfolio.equivariance import PERIODS, PROBE_GROUPS, PROBE_PERMUTATIONS, draw_probe, equivariance_curve
from portfolio.models import ARCHITECTURES, build_model, n_parameters
from portfolio.sampling import GroupSampler, estimate_scale
from portfolio.training import train


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean expected, got {v!r}")


def float_list(text):
    """'0,10,inf' -> [0.0, 10.0, inf] (sorted, without repetitions)."""
    values = sorted({float(s) for s in text.split(",") if s.strip()})
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError(f"Non-negative values expected, got {text!r}")
    return values


def int_list(text, minimum=1):
    """'25,50,100' -> [25, 50, 100] (sorted, without repetitions)."""
    values = sorted({int(s) for s in text.split(",") if s.strip()})
    if not values or any(v < minimum for v in values):
        raise argparse.ArgumentTypeError(f"Integers >= {minimum} expected, got {text!r}")
    return values


def parse_args():
    p = argparse.ArgumentParser(description="Train and backtest the portfolio network on one walk-forward block.")
    p.add_argument("--block_id", type=int, required=True,
                   help=f"Walk-forward block, 0..{config.N_BLOCKS - 1} (block 0 tests 2006).")
    p.add_argument("--seed", type=int, default=111, help="Seed of the initial weights and of the training batches.")
    p.add_argument("--eval_seed", type=int, default=None,
                   help="Seed of the evaluation groups (default: --seed).")
    p.add_argument("--arch", choices=ARCHITECTURES, default="deep_sets")
    p.add_argument("--risk_aversion", type=float_list, required=True,
                   help="Risk aversion lambda of the objective, comma-separated; 'inf' minimizes "
                        "the variance alone.")
    p.add_argument("--epochs", type=int_list, required=True,
                   help="Epoch counts, comma-separated: training runs to the largest and every "
                        "value is evaluated.")
    p.add_argument("--train_markets", type=str, required=True,
                   help="'all' or a comma-separated list of the markets of --data_dir (us, japan, canada, europe).")
    p.add_argument("--test_markets", type=str, default="all",
                   help="'all' or a comma-separated list.")
    p.add_argument("--probe_epochs", type=lambda s: int_list(s, minimum=0), default=[],
                   help="Epochs at which the equivariance error is measured, comma-separated "
                        "(0: initial weights). Needs a single training market.")
    p.add_argument("--eval_samples", type=int, default=config.EVAL_SAMPLES,
                   help="Groups per rebalance in the ensemble (lower it only for quick tests).")
    p.add_argument("--data_dir", type=str, default="data/pit",
                   help="Clean panels of one universe: data/pit or data/biased.")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--save_models", type=str2bool, default=True)
    p.add_argument("--threads", type=int, default=0, help="torch threads (0: torch default).")
    return p.parse_args()


def write_json(path, obj):
    """Atomic write: runs in parallel may write the same file at once."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def check_run_config(out_dir, train_markets, eval_samples):
    """Writes run_config.json, or checks that the directory was used with the same settings."""
    settings = {"train_markets": train_markets, "eval_samples": eval_samples,
                "config": {k: getattr(config, k) for k in dir(config) if k.isupper()}}
    settings = json.loads(json.dumps(settings))
    path = os.path.join(out_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as f:
            if json.load(f) != settings:
                raise RuntimeError(f"{path} was written with other settings: use another --out_dir.")
    else:
        write_json(path, settings)


def lam_label(lam):
    return "inf" if math.isinf(lam) else f"{lam:g}"


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    eval_seed = args.seed if args.eval_seed is None else args.eval_seed
    lams = args.risk_aversion
    tag = f"{args.arch}_seed{args.seed}_block{args.block_id}"
    steps_per_epoch = config.SAMPLES_PER_EPOCH // config.BATCH_SIZE

    available = list_markets(args.data_dir)
    train_names = resolve_markets(args.train_markets, available)
    test_names = resolve_markets(args.test_markets, available)
    if args.probe_epochs and len(train_names) != 1:
        raise ValueError("--probe_epochs needs a single training market.")
    os.makedirs(args.out_dir, exist_ok=True)
    check_run_config(args.out_dir, train_names, args.eval_samples)

    t0 = time.time()
    anchor = walk_forward_anchor(args.data_dir)
    splits = {name: walk_forward_split(load_market(args.data_dir, name), args.block_id, anchor)
              for name in available if name in train_names or name in test_names}
    train_splits = [splits[n][0] for n in train_names]
    test_year = splits[test_names[0]][1].dates[config.WINDOW].year

    print(f"Block {args.block_id} (test {test_year}) | arch {args.arch} | seed {args.seed} | "
          f"train {'+'.join(train_names)} | test {'+'.join(test_names)}")
    print(f"  lambda: {', '.join(lam_label(x) for x in lams)} | epochs: {', '.join(map(str, args.epochs))} "
          f"({steps_per_epoch} steps each) | data loaded in {time.time() - t0:.0f} s")

    # Feature scale of the block (shared by every seed and λ)
    t0 = time.time()
    scale = estimate_scale(train_splits, args.block_id)
    os.makedirs(os.path.join(args.out_dir, "scales"), exist_ok=True)
    write_json(os.path.join(args.out_dir, "scales", f"scale_block{args.block_id}.json"),
               {"block_id": args.block_id, "train_markets": train_names,
                "groups": config.SCALE_GROUPS, **scale.to_dict()})
    print(f"  feature scale from {config.SCALE_GROUPS} training groups ({time.time() - t0:.0f} s)")

    # Equivariance probes of the block (shared by every seed, λ and epoch)
    probes = {}
    if args.probe_epochs:
        train_split, test_split = splits[train_names[0]]
        probes = {"train": draw_probe(train_split, args.block_id, "train", scale),
                  "test": draw_probe(test_split, args.block_id, "test", scale)}
        print(f"  equivariance probes: {PROBE_GROUPS} groups x {PROBE_PERMUTATIONS} permutations per period")

    # One model per λ, all with the same initial weights
    torch.manual_seed(args.seed)
    first = build_model(args.arch)
    models = [first] + [build_model(args.arch) for _ in lams[1:]]
    for m in models[1:]:
        m.load_state_dict(first.state_dict())
    initial = copy.deepcopy(first.state_dict())
    sampler = GroupSampler(train_splits, np.random.default_rng(args.seed))
    print(f"  {n_parameters(first)} parameters per model | market probabilities: "
          + ", ".join(f"{n} {p:.3f}" for n, p in zip(train_names, sampler.probs)))

    # The probe epochs only add snapshots: the batches, and so the models, do not change
    checkpoints = sorted(set(args.epochs) | {e for e in args.probe_epochs if e > 0})
    snapshots, history = train(models, lams, sampler, scale, checkpoints)
    snapshots[0] = [initial] * len(lams)
    os.makedirs(os.path.join(args.out_dir, "history"), exist_ok=True)
    history.to_csv(os.path.join(args.out_dir, "history", f"history_{tag}.csv"), index=False)

    if args.probe_epochs:
        t0 = time.time()
        equiv = equivariance_curve(args.arch, snapshots, lams, probes, args.probe_epochs, steps_per_epoch)
        os.makedirs(os.path.join(args.out_dir, "equivariance"), exist_ok=True)
        equiv.to_csv(os.path.join(args.out_dir, "equivariance", f"equivariance_{tag}.csv"), index=False)
        print_equivariance(equiv, time.time() - t0)

    # Models to evaluate: every (λ, epochs)
    runs, eval_models = [], []
    for epochs in args.epochs:
        for k, lam in enumerate(lams):
            model = build_model(args.arch)
            model.load_state_dict(snapshots[epochs][k])
            runs.append((lam, epochs))
            eval_models.append(model)
    if args.save_models:
        os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)
        torch.save({"arch": args.arch, "train_markets": train_names, "scale": scale.to_dict(),
                    "runs": [{"risk_aversion": lam, "epochs": e, "state_dict": m.state_dict()}
                             for (lam, e), m in zip(runs, eval_models)]},
                   os.path.join(args.out_dir, "models", f"models_{tag}.pt"))

    for name in test_names:
        t0 = time.time()
        split = splits[name][1]
        results = ensemble_backtest(eval_models, scale, split, eval_seed, eval_samples=args.eval_samples)
        info = {"arch": args.arch, "seed": args.seed, "eval_seed": eval_seed, "block_id": args.block_id,
                "train_markets": train_names, "universe": panel_universe(args.data_dir),
                "n_parameters": n_parameters(first), "eval_samples": args.eval_samples}
        write_market_outputs(os.path.join(args.out_dir, name), tag, name, split, runs, results, info,
                             steps_per_epoch)
        print_summary(name, runs, results, time.time() - t0)


def write_market_outputs(market_dir, tag, name, split, runs, results, info, steps_per_epoch):
    """results_*.json, traj_*.csv and holdings_*.csv of one test market; `runs` are the (λ, epochs) of `results`."""
    os.makedirs(market_dir, exist_ok=True)
    records, trajs, holdings = [], [], []
    for (lam, epochs), res in zip(runs, results):
        ident = {"risk_aversion": lam, "epochs": epochs}
        records.append({**ident, "steps": epochs * steps_per_epoch,
                        **{k: v for k, v in res.items()
                           if k not in ("daily", "daily_gross", "holdings", "universe_sizes")}})
        dates = split.dates[config.WINDOW:config.WINDOW + len(res["daily"])]
        trajs.append(pd.DataFrame({"date": dates, **ident, "ret": res["daily"], "ret_gross": res["daily_gross"]}))
        for t, held, w in res["holdings"]:
            holdings.append(pd.DataFrame({**ident, "date": split.dates[t], "asset": split.assets[held], "weight": w}))
    write_json(os.path.join(market_dir, f"results_{tag}.json"), {
        **info, "market": name,
        "test_start": str(split.dates[config.WINDOW].date()), "test_end": str(split.dates[-1].date()),
        "transaction_cost": config.TRANSACTION_COST, "portfolio_size": config.PORTFOLIO_SIZE,
        "universe_sizes": results[0]["universe_sizes"], "runs": records})
    pd.concat(trajs).to_csv(os.path.join(market_dir, f"traj_{tag}.csv"), index=False)
    pd.concat(holdings).to_csv(os.path.join(market_dir, f"holdings_{tag}.csv"), index=False)


def print_summary(name, runs, results, seconds):
    """Net Sharpe ratio of every model: one line, or a λ × epochs table."""
    rows = [{"lambda": lam_label(lam), "epochs": e, "sharpe": res["sharpe"], "turnover": res["avg_turnover"]}
            for (lam, e), res in zip(runs, results)]
    print(f"  {name}: backtest in {seconds / 60:.1f} min, {np.mean(results[0]['universe_sizes']):.0f} "
          f"eligible assets per rebalance")
    if len(rows) == 1:
        r = rows[0]
        print(f"    net Sharpe {r['sharpe']:.3f} | turnover per rebalance {r['turnover']:.3f}")
    else:
        table = pd.DataFrame(rows).pivot(index="lambda", columns="epochs", values="sharpe")
        table = table.loc[sorted(table.index, key=float)]
        print("    net Sharpe (rows lambda, columns epochs):")
        print("    " + table.round(3).to_string().replace("\n", "\n    "))


def print_equivariance(equiv, seconds):
    """Equivariance error, one table per probe period (rows epochs, columns λ)."""
    print(f"  equivariance error measured in {seconds:.0f} s (rows epochs, columns lambda):")
    for period in PERIODS:
        table = equiv[equiv["period"] == period].pivot(index="epoch", columns="risk_aversion", values="error")
        table.columns = [lam_label(c) for c in table.columns]
        print(f"    {period} probe:")
        print("    " + table.round(3).to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    main()
