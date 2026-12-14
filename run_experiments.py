"""
Runs the experiments of the paper, or part of them, as a list of independent tasks: one
per walk-forward block and seed (and per market for the benchmarks). Each task is a call
to train_portfolio.py or benchmarks.py; this script builds the calls and runs them, one
after another or in parallel.

Experiments (every model is trained on the grid λ ∈ {0, 0.1, 1, 10, 100} × epochs ∈
{10, 25, 50, 100, 200, 400, 800, 1600}, with seeds 111, 222, 333, 444 and 555, on the
blocks 0-19):

    us_model       Deep Sets trained in the US and tested in every market (Experiments 1
                   and 2); in the biased universe, tested in the US only
    single_market  one model per market (Japan, Canada, Europe), trained and tested in it
                   (Experiment 3; in the US it is the us_model)
    multi_market   one model trained on the four markets at once and tested in each
                   (Experiment 3)
    mlp            the flat MLP trained and tested in the US, with its equivariance error
                   during training (architecture ablation of Experiment 1); its grid goes
                   on to 6400 epochs, to follow the error further
    benchmarks     the seven benchmark portfolios of every market (biased universe: US only)
    paper          what the paper reports: all of the above in the point-in-time universe,
                   and us_model and benchmarks in the biased one

Usage:
    python run_experiments.py --experiment paper --universe pit,biased --jobs 8
    python run_experiments.py --experiment us_model --universe pit --list     # print the tasks
    python run_experiments.py --experiment us_model --universe pit --task 17  # run task 17 only
    python run_experiments.py --experiment paper --universe pit,biased --quick   # smoke test

--list prints one command per task, to run them with any scheduler; --task runs a single
task by its index in that list (for instance, a SLURM array index). Tasks whose outputs
already exist are skipped (--force runs them again), so an interrupted run is resumed by
launching the same command. Outputs go to <results_root>/<universe>/<experiment>/ and the
log of each task to its logs/ folder.

"""
import argparse
import os
import posixpath
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from portfolio import config

ROOT = os.path.dirname(os.path.abspath(__file__))
MARKETS = ("us", "japan", "canada", "europe")
OTHER_MARKETS = ("japan", "canada", "europe")
SEEDS = (111, 222, 333, 444, 555)
GRID = {"risk_aversion": "0,0.1,1,10,100", "epochs": "10,25,50,100,200,400,800,1600"}
MLP_GRID = {"risk_aversion": "0,0.1,1,10,100,1000", "epochs": "10,25,50,100,200,400,800,1600,3200,6400",
            "probe_epochs": "0,1,2,3,5,7,10,15,25,35,50,70,100,150,200,300,400,600,800,1200,1600,"
                            "2400,3200,4800,6400"}
EXPERIMENTS = ("us_model", "single_market", "multi_market", "mlp", "benchmarks")
PAPER = {"pit": EXPERIMENTS, "biased": ("us_model", "benchmarks")}
# Markets of each experiment by default (the paper's): test markets of us_model and
# multi_market, trained markets of single_market, markets of the benchmarks
DEFAULT_MARKETS = {"pit": {"us_model": MARKETS, "single_market": OTHER_MARKETS, "multi_market": MARKETS,
                           "mlp": ("us",), "benchmarks": MARKETS},
                   "biased": {"us_model": ("us",), "single_market": OTHER_MARKETS, "multi_market": MARKETS,
                              "mlp": ("us",), "benchmarks": ("us",)}}
# Settings of --quick: a validation and a test block, one seed, a tiny grid and small ensembles
QUICK = {"blocks": [0, 5], "seeds": [111], "eval_samples": 2000,
         "grid": {"risk_aversion": "1,10", "epochs": "2,4"},
         "mlp_grid": {"risk_aversion": "1,10", "epochs": "2,4", "probe_epochs": "0,1,2,4"}}
COST = {"mlp": 4.0, "multi_market": 1.3, "us_model": 1.0, "single_market": 0.8, "benchmarks": 0.1}


@dataclass
class Task:
    experiment: str
    name: str
    args: list
    outputs: list = field(default_factory=list)
    log: str = ""

    def command(self):
        return [sys.executable, *self.args]

    def done(self):
        return bool(self.outputs) and all(os.path.exists(os.path.join(ROOT, p)) for p in self.outputs)


def int_range(text):
    """'0-19' or '5,6,10-12' -> [0, ..., 19] or [5, 6, 10, 11, 12]."""
    values = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            values.update(range(int(a), int(b) + 1))
        elif part:
            values.add(int(part))
    return sorted(values)


def names(text, options, what):
    chosen = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in options]
    if unknown or not chosen:
        raise SystemExit(f"Unknown {what} {unknown or text!r}. Options: {', '.join(options)}.")
    return chosen


def parse_args():
    p = argparse.ArgumentParser(description="Run the experiments of the paper as independent tasks.")
    p.add_argument("--experiment", default="paper",
                   help=f"Comma-separated: {', '.join(EXPERIMENTS)} or paper (default).")
    p.add_argument("--universe", default="pit",
                   help="Comma-separated folders of --data_root: pit, biased (default pit) or your own, "
                        "e.g. synthetic (with the settings of pit).")
    p.add_argument("--markets", default=None,
                   help="Comma-separated markets for every experiment, instead of the paper's: test "
                        "markets of us_model and multi_market, trained markets of single_market, "
                        "markets of the benchmarks.")
    p.add_argument("--blocks", type=int_range, default=list(range(config.N_BLOCKS)),
                   help="Walk-forward blocks, e.g. 0-19 (default) or 5,6.")
    p.add_argument("--seeds", type=int_range, default=list(SEEDS), help="Seeds (default 111,222,333,444,555).")
    p.add_argument("--data_root", default="data", help="Folder with the pit/ and biased/ panels (default data).")
    p.add_argument("--results_root", default=None, help="Output folder (default results/, or results_quick/).")
    p.add_argument("--jobs", type=int, default=1, help="Tasks run in parallel.")
    p.add_argument("--list", action="store_true", help="Print the tasks and their commands, and exit.")
    p.add_argument("--task", type=int, default=None, help="Run only the task with this index of --list.")
    p.add_argument("--force", action="store_true", help="Run tasks even if their outputs exist.")
    p.add_argument("--quick", action="store_true",
                   help="Smoke test: blocks 0 and 5, seed 111, a tiny grid and 2,000 ensemble groups.")
    return p.parse_args()


def build_tasks(args):
    """Every task of the selected experiments and universes, in a fixed order."""
    experiments = names(args.experiment, (*EXPERIMENTS, "paper"), "experiment")
    universes = [u.strip() for u in args.universe.split(",") if u.strip()]
    blocks, seeds = args.blocks, args.seeds
    grid, mlp_grid, eval_samples = GRID, MLP_GRID, config.EVAL_SAMPLES
    if args.quick:
        blocks, seeds, eval_samples = QUICK["blocks"], QUICK["seeds"], QUICK["eval_samples"]
        grid, mlp_grid = QUICK["grid"], QUICK["mlp_grid"]
    results_root = args.results_root or ("results_quick" if args.quick else "results")

    tasks = []
    for universe in universes:
        data_dir = posixpath.join(args.data_root, universe)
        selected = PAPER.get(universe, PAPER["pit"]) if "paper" in experiments else experiments
        for experiment in EXPERIMENTS:
            if experiment not in selected:
                continue
            markets = names(args.markets, MARKETS + tuple(_extra_markets(data_dir)), "market") \
                if args.markets else DEFAULT_MARKETS.get(universe, DEFAULT_MARKETS["pit"])[experiment]
            out = posixpath.join(results_root, universe, experiment)
            if experiment == "benchmarks":
                for block in blocks:
                    for market in markets:
                        tasks.append(Task(experiment, f"{universe}_benchmarks_{market}_block{block}",
                                          ["benchmarks.py", "--market", market, "--block_id", str(block),
                                           "--data_dir", data_dir, "--out_dir", out],
                                          [posixpath.join(out, market, f"benchmarks_block{block}.json")]))
                continue
            # (label, output folder, train markets, test markets, architecture, grid)
            if experiment == "us_model":
                runs = [("", out, ["us"], markets, "deep_sets", grid)]
            elif experiment == "single_market":
                runs = [(f"_{m}", posixpath.join(out, m), [m], [m], "deep_sets", grid) for m in markets]
            elif experiment == "multi_market":
                runs = [("", out, markets, markets, "deep_sets", grid)]
            else:
                runs = [("", out, ["us"], ["us"], "mlp", mlp_grid)]
            for label, run_out, train, test, arch, g in runs:
                for block in blocks:
                    for seed in seeds:
                        tag = f"{arch}_seed{seed}_block{block}"
                        cmd = ["train_portfolio.py", "--block_id", str(block), "--seed", str(seed),
                               "--arch", arch, "--train_markets", ",".join(train),
                               "--test_markets", ",".join(test),
                               "--risk_aversion", g["risk_aversion"], "--epochs", g["epochs"],
                               "--eval_samples", str(eval_samples), "--data_dir", data_dir, "--out_dir", run_out]
                        outputs = [posixpath.join(run_out, m, f"results_{tag}.json") for m in test]
                        if "probe_epochs" in g:
                            cmd += ["--probe_epochs", g["probe_epochs"]]
                            outputs.append(posixpath.join(run_out, "equivariance", f"equivariance_{tag}.csv"))
                        tasks.append(Task(experiment, f"{universe}_{experiment}{label}_block{block}_seed{seed}",
                                          cmd, outputs))
    for task in tasks:
        out = task.args[task.args.index("--out_dir") + 1]
        task.log = posixpath.join(out, "logs", f"{task.name}.log")
    return tasks


def _extra_markets(data_dir):
    """Markets of data_dir besides the four of the paper (for --markets)."""
    if not os.path.isdir(data_dir):
        return []
    return [m for m in os.listdir(data_dir) if os.path.exists(os.path.join(data_dir, m, "returns.csv"))]


def run(task, threads):
    """Runs one task with its output to its log file. Returns (task, seconds, return code)."""
    log_path = os.path.join(ROOT, task.log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = task.command()
    env = dict(os.environ)
    if threads:
        if cmd[1] == "train_portfolio.py":
            cmd += ["--threads", str(threads)]
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(threads)
    start = time.time()
    with open(log_path, "w") as log:
        log.write(shlex.join(cmd) + "\n\n")
        log.flush()
        code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return task, time.time() - start, code


def main():
    args = parse_args()
    tasks = build_tasks(args)
    if args.list:
        for i, task in enumerate(tasks):
            print(f"{i}\t{'done' if task.done() else 'todo'}\tpython {shlex.join(task.args)}")
        return
    if args.task is not None:
        if not 0 <= args.task < len(tasks):
            raise SystemExit(f"--task must be in 0..{len(tasks) - 1}.")
        tasks = [tasks[args.task]]
        args.force = True

    pending = [t for t in tasks if args.force or not t.done()]
    print(f"{len(tasks)} tasks, {len(tasks) - len(pending)} already done, {len(pending)} to run "
          f"with {args.jobs} in parallel.")
    # Longest tasks first, so that parallel jobs finish together
    pending.sort(key=lambda t: -COST[t.experiment])
    threads = max(1, (os.cpu_count() or 1) // args.jobs) if args.jobs > 1 else 0
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run, t, threads) for t in pending]
        for n, future in enumerate(as_completed(futures), 1):
            task, seconds, code = future.result()
            status = "done" if code == 0 else f"FAILED (exit {code}, see {task.log})"
            print(f"[{n}/{len(pending)}] {task.name}: {status} in {seconds / 60:.1f} min", flush=True)
            if code != 0:
                failed.append(task)
    if failed:
        raise SystemExit(f"{len(failed)} tasks failed: {', '.join(t.name for t in failed)}")


if __name__ == "__main__":
    main()
