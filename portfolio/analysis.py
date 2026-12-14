"""
Loading the outputs of train_portfolio.py and benchmarks.py, performance metrics and the
choice of λ and epochs on the validation years. Every metric is computed on daily net
returns unless stated otherwise; the period of a strategy is the concatenation of the
test years of the selected blocks.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from . import config

_RUN_FILE = re.compile(r"(?P<kind>results|traj|holdings)_(?P<arch>.+)_seed(?P<seed>\d+)_block(?P<block>\d+)\.(json|csv)$")


# ── Loading ───────────────────────────────────────────────────────────────────────────

def _run_files(out_dir, market, kind, arch=None):
    pattern = os.path.join(out_dir, market, f"{kind}_{arch or '*'}_seed*_block*.*")
    for path in sorted(glob.glob(pattern)):
        m = _RUN_FILE.search(os.path.basename(path))
        if m and m["kind"] == kind:
            yield path, m["arch"], int(m["seed"]), int(m["block"])


def load_runs(out_dir, market, arch=None):
    """
    One row per (arch, seed, block, λ, epochs) of the results_*.json files of a market,
    with the calendar year of the test, the metrics and the turnover per rebalance.
    """
    rows = []
    for path, _, _, _ in _run_files(out_dir, market, "results", arch):
        with open(path) as f:
            d = json.load(f)
        base = {"arch": d["arch"], "seed": d["seed"], "block_id": d["block_id"],
                "test_year": int(d["test_start"][:4]), "market": d["market"],
                "train_markets": "+".join(d["train_markets"])}
        rows += [{**base, **r} for r in d["runs"]]
    return pd.DataFrame(rows)


def load_returns(out_dir, market, arch=None):
    """Daily returns of every run of a market (long format, from traj_*.csv)."""
    parts = []
    for path, a, seed, block in _run_files(out_dir, market, "traj", arch):
        df = pd.read_csv(path, parse_dates=["date"])
        df.insert(0, "block_id", block)
        df.insert(0, "seed", seed)
        df.insert(0, "arch", a)
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_holdings(out_dir, market, arch=None):
    """Portfolio of every rebalance of every run of a market (long format, from holdings_*.csv)."""
    parts = []
    for path, a, seed, block in _run_files(out_dir, market, "holdings", arch):
        df = pd.read_csv(path, parse_dates=["date"])
        df.insert(0, "block_id", block)
        df.insert(0, "seed", seed)
        df.insert(0, "arch", a)
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_benchmarks(bench_dir, market):
    """
    (returns, runs) of the benchmarks of a market: daily returns in long format and one
    row per (block, benchmark) with the metrics and turnover of benchmarks_block*.json.
    """
    returns, rows = [], []
    for path in sorted(glob.glob(os.path.join(bench_dir, market, "benchmarks_block*.json"))):
        block = int(re.search(r"block(\d+)", os.path.basename(path))[1])
        with open(path) as f:
            d = json.load(f)
        rows += [{"block_id": block, "strategy": k, **v} for k, v in d["benchmarks"].items()]
        traj = pd.read_csv(os.path.join(bench_dir, market, f"benchmarks_traj_block{block}.csv"),
                           parse_dates=["date"])
        traj.insert(0, "block_id", block)
        returns.append(traj)
    return (pd.concat(returns, ignore_index=True) if returns else pd.DataFrame(),
            pd.DataFrame(rows))


def select(df, blocks=None, **equal):
    """Rows of df in `blocks` (block_id) whose columns equal the given values."""
    mask = np.ones(len(df), dtype=bool)
    if blocks is not None:
        mask &= df["block_id"].isin(list(blocks)).values
    for col, value in equal.items():
        mask &= (df[col] == value).values
    return df[mask]


def missing_runs(df, blocks, seeds):
    """(block, seed) pairs of the grid without a run in df."""
    have = {(int(b), int(s)) for b, s in zip(df["block_id"], df["seed"])}
    return [(int(b), int(s)) for b in blocks for s in seeds if (int(b), int(s)) not in have]


# ── Metrics ───────────────────────────────────────────────────────────────────────────

def series_metrics(r):
    """Annualized Sharpe, return, volatility and Sortino, and the maximum drawdown of a daily series."""
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    n, ann = len(r), config.PERIODS_PER_YEAR
    if n < 2:
        return {k: np.nan for k in ("sharpe", "ann_return", "ann_vol", "sortino", "max_drawdown")}
    equity = np.cumprod(1.0 + r)
    downside = np.sqrt((np.minimum(r, 0.0) ** 2).mean() + 1e-12)
    return {"sharpe": r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(ann),
            "ann_return": equity[-1] ** (ann / n) - 1.0,
            "ann_vol": r.std(ddof=1) * np.sqrt(ann),
            "sortino": r.mean() / downside * np.sqrt(ann),
            "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1.0).min())}


def seed_metrics(series):
    """series_metrics of every seed (columns of a date × seed matrix)."""
    return pd.DataFrame({seed: series_metrics(series[seed].dropna()) for seed in series.columns}).T


def yearly_metric(series, metric="sharpe"):
    """A metric of series_metrics in every calendar year of a daily series (indexed by date)."""
    s = pd.Series(series).dropna()
    return s.groupby(s.index.year.rename("year")).apply(lambda r: series_metrics(r)[metric])


def annual_turnover(turnovers):
    """
    Annual turnover of one test year from its turnover per rebalance, without the
    initial purchase (the year starts in cash): the mean turnover of the other
    rebalances times the number of rebalances.
    """
    t = np.asarray(turnovers, dtype=np.float64)
    return float(t[1:].mean() * len(t)) if len(t) > 1 else np.nan


# ── Choice of λ and epochs on the validation years ────────────────────────────────────

def _yearly_sums(returns):
    """Number, sum and sum of squares of the daily returns of each (λ, epochs, seed, year)."""
    r = returns[np.isfinite(returns["ret"].values)]
    keys = [r["risk_aversion"], r["epochs"], r["seed"], r["date"].dt.year.rename("year")]
    return pd.DataFrame({"n": r["ret"].groupby(keys).size(),
                         "s1": r["ret"].groupby(keys).sum(),
                         "s2": (r["ret"] ** 2).groupby(keys).sum()})


def validation_scores(returns, years):
    """
    Score of every grid point (λ, epochs) over the validation years `years`.

    `returns` are the daily net returns of a grid of runs (load_returns of one directory
    and market): every (λ, epochs) of every seed and block. The score of a grid point is
    the mean over seeds of the Sharpe ratio of each seed's daily returns over the
    validation years.

    A model tested in several markets (the multi-market model) is scored on all of them:
    `returns` is then {market: returns of the grid in that market}, and the score of a
    grid point is the mean over markets of its score in each market.

    Returns a Series indexed by (risk_aversion, epochs).
    """
    by_market = returns.values() if isinstance(returns, dict) else [returns]
    years = list(years)
    scores = []
    for r in by_market:
        s = _yearly_sums(r)
        s = s[s.index.get_level_values("year").isin(years)]
        if s.empty:
            continue
        p = s.groupby(level=["risk_aversion", "epochs", "seed"]).sum()
        mean = p["s1"] / p["n"]
        sd = np.sqrt(((p["s2"] - p["s1"] * mean) / (p["n"] - 1)).clip(lower=0.0))
        sharpe = mean / (sd + 1e-12) * np.sqrt(config.PERIODS_PER_YEAR)     # as series_metrics
        scores.append(sharpe.groupby(level=["risk_aversion", "epochs"]).mean())
    if not scores:
        raise ValueError(f"No returns in the validation years {years}.")
    return pd.concat(scores, axis=1).mean(axis=1).sort_index()


def validation_choice(returns, years):
    """
    Grid point (λ, epochs) with the highest validation_scores over the validation years
    `years`: the λ and epochs of the model in every test year. Ties go to the smaller λ
    and then to fewer epochs.

    Returns {"risk_aversion": λ, "epochs": epochs, "score": its score}.
    """
    score = validation_scores(returns, years)
    lam, epochs = score.idxmax()
    return {"risk_aversion": lam, "epochs": int(epochs), "score": score.max()}


def chosen_rows(df, choice, years):
    """
    Rows of df (runs, returns or holdings of a grid) at the grid point chosen for their
    year. `choice` has columns risk_aversion and epochs indexed by year; `years` is the
    calendar year of each row (df["date"].dt.year for returns and holdings,
    df["test_year"] for runs). Rows of a year without a choice are dropped.
    """
    years = np.asarray(years)
    lam = choice["risk_aversion"].reindex(years).values
    epochs = choice["epochs"].reindex(years).values
    return df[(df["risk_aversion"].values == lam) & (df["epochs"].values == epochs)]
