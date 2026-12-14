"""
Builds paper/paper_data/ from the outputs of run_experiments.py. It chooses the λ and the
number of epochs of every model on the validation years (2006-2010) and keeps, for the
test years (2011-2025), what the tables and figures of the paper need. Nothing it writes
identifies an asset or the composition of an index: there are only portfolio-level
series, and the holdings enter only through their percentiles within the universe.

    python export_results.py                          # results/ and data/ -> paper/paper_data/
    python export_results.py --results_dir results_quick --out paper_data_quick

Models (column `model`), as laid out by run_experiments.py in results/<universe>/:

    us_model       us_model/        trained in the US, tested in every market (Experiments 1 and 2)
    single_market  single_market/<market>/   trained and tested in one market (Experiment 3)
    multi_market   multi_market/    trained on several markets, tested in each (Experiment 3)
    mlp            mlp/             the flat MLP of the architecture ablation (Experiment 1)

Every model is chosen once, on the markets it was trained on (the mean of its Sharpe
ratio over them if there are several), among the λ of config.VALIDATION_RISK_AVERSIONS and
every epoch count of its grid, and keeps that choice in every test year and every market
it is tested in (portfolio.analysis.validation_choice).

Writes, in --out:
    info.json                 test and validation years, λ of the validation, seeds, cost
    choices.csv               λ and epochs chosen by each model, with their validation Sharpe ratio
    validation_scores.csv     validation Sharpe ratio of every grid point each model chooses from
    grid_yearly.csv.gz        per grid point, seed and year (validation and test): number, sum, sum
                              of squares and sum of log(1 + r) of the daily net returns
    model_returns.csv.gz      daily net (ret) and gross (ret_gross) returns of each model at its
                              chosen grid point, per seed, over the test years
    model_turnover.csv        annual turnover of each model, per seed and test year
    benchmark_returns.csv.gz  daily net and gross returns of the benchmarks over the test years
    benchmark_turnover.csv    annual turnover of the benchmarks, per test year
    holdings_percentiles.csv  per rebalance of the test years and seed: the percentile (0-100) of
                              the model's holdings within the eligible universe of that day on six
                              characteristics (CHARACTERISTICS), averaged with the portfolio weights
    mlp_equivariance.csv      equivariance error of the MLP per λ, probe period, epoch and seed,
                              mean over blocks (blocks: how many)
    models/<universe>_<model>[_<market>].pt
                              weights of the model at its chosen grid point for every seed and
                              block, with the feature scale of the block (evaluate_pretrained.py)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from portfolio import analysis as an, config
from portfolio.data import eligibility_matrix, load_market

SEEDS = (111, 222, 333, 444, 555)       # seeds of the paper
CHARACTERISTICS = ("sigma_252", "beta", "rho_avg", "sigma_idio", "m_252_21", "dist_high")


def parse_args():
    p = argparse.ArgumentParser(description="Choose lambda and epochs on the validation years and export the "
                                            "test results the paper is built from.")
    p.add_argument("--results_dir", default="results", help="Outputs of run_experiments.py (default results).")
    p.add_argument("--data_dir", default="data",
                   help="Folder with the pit/ and biased/ panels, for the holdings percentiles (default data).")
    p.add_argument("--out", default="paper/paper_data", help="Output folder (default paper/paper_data).")
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)),
                   help="Seeds to use, comma-separated (default those of the paper).")
    return p.parse_args()


# ── Runs of the results folder ────────────────────────────────────────────────────────

def model_dirs(universe_dir):
    """(model, label, run folder) of every model in results/<universe>/."""
    found = []
    for model in ("us_model", "multi_market", "mlp"):
        if (universe_dir / model).is_dir():
            found.append((model, model, universe_dir / model))
    single = universe_dir / "single_market"
    if single.is_dir():
        found += [("single_market", f"single_market_{d.name}", d) for d in sorted(single.iterdir()) if d.is_dir()]
    return found


def tested_markets(run_dir, pattern="results_*.json"):
    """Markets of a run folder: its subfolders with outputs (results_*.json, or benchmarks_block*.json)."""
    return [d.name for d in sorted(run_dir.iterdir()) if d.is_dir() and any(d.glob(pattern))]


def grid(run_dir, market, seeds):
    """Runs and daily returns of the grid of a model in one market, for `seeds`."""
    runs = an.load_runs(str(run_dir), market)
    returns = an.load_returns(str(run_dir), market)
    runs, returns = runs[runs["seed"].isin(seeds)], returns[returns["seed"].isin(seeds)]
    if runs.empty:
        raise FileNotFoundError(f"No runs of seeds {seeds} in {run_dir / market}.")
    missing = an.missing_runs(runs, range(config.N_BLOCKS), seeds)
    if missing:
        print(f"  {run_dir.name}/{market}: {len(missing)} (block, seed) runs missing: {missing}")
    return runs, returns


def yearly_sums(returns):
    """n, sum, sum of squares and sum of log(1 + r) of the net returns per grid point, seed and year."""
    r = returns[np.isfinite(returns["ret"].values)]
    keys = [r["risk_aversion"], r["epochs"], r["seed"], r["date"].dt.year.rename("year")]
    g = r["ret"].groupby(keys)
    return pd.DataFrame({"n": g.size(), "sum": g.sum(), "sum_sq": (r["ret"] ** 2).groupby(keys).sum(),
                         "sum_log": np.log1p(r["ret"]).groupby(keys).sum()}).reset_index()


# ── Characteristics of the eligible assets and percentiles of the holdings ────────────

def asset_characteristics(data_dir, market, dates):
    """
    Characteristics of every asset eligible at each of `dates`, over the WINDOW log returns
    before it, against the whole eligible universe: annualized volatility, beta on the
    equal-weighted return of the universe and annualized volatility of the residuals,
    average correlation with the other eligible assets, 12-1 momentum and log distance
    below the highest price of the window (the 52-week high). Each is then turned into
    its percentile (0-100) among the eligible assets of the day.
    """
    m = load_market(str(data_dir), market)
    log = m.log.values
    eligible = eligibility_matrix(log, m.member.values)
    ann = np.sqrt(config.PERIODS_PER_YEAR)
    parts = []
    for p in m.simple.index.get_indexer(pd.DatetimeIndex(sorted(set(dates)))):
        cand = np.flatnonzero(eligible[p])
        w = log[p - config.WINDOW:p, cand]
        c = w - w.mean(axis=0)
        e = c.mean(axis=1)                              # equal-weighted universe, centered
        beta = (c * e[:, None]).sum(axis=0) / (e @ e)
        sd = c.std(axis=0, ddof=1)
        z = c / sd
        rho = ((z.T @ z) / (len(w) - 1)).sum(axis=1)
        price = np.cumsum(w, axis=0)                    # log price, 0 at the start of the window
        parts.append(pd.DataFrame({
            "date": m.simple.index[p], "asset": m.simple.columns[cand],
            "sigma_252": sd * ann, "beta": beta, "sigma_idio": (c - np.outer(e, beta)).std(axis=0, ddof=1) * ann,
            "rho_avg": (rho - 1.0) / (len(cand) - 1), "m_252_21": w[:-21].sum(axis=0),
            "dist_high": np.maximum(price.max(axis=0), 0.0) - price[-1]}))
    chars = pd.concat(parts, ignore_index=True)
    pct = chars.groupby("date")[list(CHARACTERISTICS)].rank(pct=True) * 100.0
    return chars[["date", "asset"]].join(pct)


def holdings_percentiles(holdings, percentiles):
    """Per (seed, date): the percentiles of the assets held, averaged with the portfolio weights."""
    h = holdings.merge(percentiles, on=["date", "asset"], how="left")
    if h[list(CHARACTERISTICS)].isna().any().any():
        raise ValueError("Held assets without characteristics: are the panels those of the runs?")
    h["w"] = h["weight"] / h.groupby(["seed", "date"])["weight"].transform("sum")
    weighted = h[list(CHARACTERISTICS)].mul(h["w"], axis=0).groupby([h["seed"], h["date"]]).sum()
    return weighted.reset_index()


# ── Export ────────────────────────────────────────────────────────────────────────────

def export_models(run_dir, choice, seeds, path, tags):
    """Weights of a model at its chosen grid point, for every seed and block, in one file."""
    runs, arch, train_markets = [], None, None
    for f in sorted((run_dir / "models").glob("models_*_seed*_block*.pt")):
        seed, block = map(int, re.search(r"seed(\d+)_block(\d+)", f.name).groups())
        if seed not in seeds:
            continue
        d = torch.load(f, weights_only=True)
        arch, train_markets = d["arch"], d["train_markets"]
        point = [r for r in d["runs"] if r["risk_aversion"] == choice["risk_aversion"]
                 and r["epochs"] == choice["epochs"]]
        if len(point) != 1:
            raise ValueError(f"{f}: no checkpoint at lambda = {choice['risk_aversion']}, {choice['epochs']} epochs.")
        runs.append({"seed": seed, "block_id": block, "scale": d["scale"], "state_dict": point[0]["state_dict"]})
    if runs:
        torch.save({**tags, "arch": arch, "train_markets": train_markets,
                    "risk_aversion": float(choice["risk_aversion"]), "epochs": int(choice["epochs"]),
                    "runs": sorted(runs, key=lambda r: (r["seed"], r["block_id"]))}, path)
    return len(runs)


def main():
    args = parse_args()
    results_dir, data_dir, out = Path(args.results_dir), Path(args.data_dir), Path(args.out)
    seeds = [int(s) for s in args.seeds.split(",")]
    (out / "models").mkdir(parents=True, exist_ok=True)
    keep = {k: [] for k in ("choices", "scores", "grid", "returns", "turnover", "percentiles",
                            "bench_returns", "bench_turnover", "equivariance")}
    years = {}

    for universe in ("pit", "biased"):
        udir = results_dir / universe
        if not udir.is_dir():
            continue
        print(f"{universe} universe")
        rebalances = {}           # market -> holdings of every model, for the characteristics
        for model, label, run_dir in model_dirs(udir):
            markets = tested_markets(run_dir)
            grids = {m: grid(run_dir, m, seeds) for m in markets}
            runs0 = next(iter(grids.values()))[0]
            first_year = int((runs0["test_year"] - runs0["block_id"]).iloc[0])
            validation = [first_year + b for b in config.VALIDATION_BLOCKS]
            test = [first_year + b for b in config.TEST_BLOCKS]
            years = {"years": test, "validation_years": validation}

            # The choice: on the markets the model was trained on
            trained = runs0["train_markets"].iloc[0].split("+")
            if not set(trained) <= set(markets):
                raise ValueError(f"{run_dir}: the model was not tested in its training markets {trained}.")
            lams = config.VALIDATION_RISK_AVERSIONS
            candidates = {m: grids[m][1][grids[m][1]["risk_aversion"].astype(float).isin(lams)] for m in trained}
            c = an.validation_choice(candidates, validation)
            scores = an.validation_scores(candidates, validation)
            tag = {"universe": universe, "model": label}
            keep["choices"].append(pd.DataFrame([{**tag, "train_markets": "+".join(trained),
                                                  "risk_aversion": c["risk_aversion"], "epochs": c["epochs"],
                                                  "validation_sharpe": c["score"]}]))
            keep["scores"].append(scores.rename("validation_sharpe").reset_index().assign(**tag))
            print(f"  {label}: lambda = {c['risk_aversion']:g}, {c['epochs']} epochs "
                  f"(validation Sharpe {c['score']:.3f} on {'+'.join(trained)})")
            choice = pd.DataFrame({"risk_aversion": c["risk_aversion"], "epochs": c["epochs"]},
                                  index=pd.Index(test, name="year"))

            for market, (runs, returns) in grids.items():
                tag = {"universe": universe, "model": model, "market": market}
                keep["grid"].append(yearly_sums(returns).assign(**tag))
                ret = an.chosen_rows(returns, choice, returns["date"].dt.year)
                keep["returns"].append(ret[["seed", "date", "ret", "ret_gross"]].assign(**tag))
                picked = an.chosen_rows(runs, choice, runs["test_year"])
                keep["turnover"].append(pd.DataFrame({**tag, "seed": picked["seed"].values,
                                                      "year": picked["test_year"].values,
                                                      "turnover": picked["turnovers"].apply(an.annual_turnover).values}))
                holdings = an.load_holdings(str(run_dir), market)
                holdings = holdings[holdings["seed"].isin(seeds)]
                holdings = an.chosen_rows(holdings, choice, holdings["date"].dt.year)
                rebalances.setdefault(market, []).append((tag, holdings[["seed", "date", "asset", "weight"]]))

            suffix = "" if label == model else f"_{label.removeprefix(model + '_')}"
            n = export_models(run_dir, c, seeds, out / "models" / f"{universe}_{model}{suffix}.pt",
                              {"universe": universe, "model": model})
            print(f"    {n} (seed, block) models exported")

            if model == "mlp" and (run_dir / "equivariance").is_dir():
                parts = []
                for f in sorted((run_dir / "equivariance").glob("equivariance_*.csv")):
                    seed, block = map(int, re.search(r"seed(\d+)_block(\d+)", f.name).groups())
                    if seed in seeds:
                        parts.append(pd.read_csv(f).assign(seed=seed, block_id=block))
                e = pd.concat(parts, ignore_index=True)
                k = ["risk_aversion", "period", "epoch", "seed"]
                mean = e.groupby(k)[["error", "perm_distance", "group_distance"]].mean()
                keep["equivariance"].append(mean.assign(blocks=e.groupby(k)["block_id"].nunique())
                                            .reset_index().assign(universe=universe))

        bench = udir / "benchmarks"
        for market in (tested_markets(bench, "benchmarks_block*.json") if bench.is_dir() else []):
            returns, runs = an.load_benchmarks(str(bench), market)
            tag = {"universe": universe, "market": market}
            block_year = returns.groupby("block_id")["date"].min().dt.year
            first_year = int((block_year - block_year.index).iloc[0])
            years = years or {"years": [first_year + b for b in config.TEST_BLOCKS],
                              "validation_years": [first_year + b for b in config.VALIDATION_BLOCKS]}
            keep["bench_returns"].append(an.select(returns, config.TEST_BLOCKS)[["strategy", "date", "ret", "ret_gross"]]
                                         .assign(**tag))
            runs = an.select(runs, config.TEST_BLOCKS)
            keep["bench_turnover"].append(pd.DataFrame({**tag, "strategy": runs["strategy"].values,
                                                        "year": first_year + runs["block_id"].values,
                                                        "turnover": runs["turnovers"].apply(an.annual_turnover).values}))
        print("  benchmarks done")

        # Percentiles of the holdings, at the rebalances of the test years
        for market, held in rebalances.items():
            panel = data_dir / universe
            if not (panel / market / "returns.csv").exists():
                print(f"  no panel of {market} in {panel}: holdings percentiles skipped")
                continue
            held = [(tag, h[h["date"].dt.year.isin(years["years"])]) for tag, h in held]
            pct = asset_characteristics(panel, market, pd.concat([h["date"] for _, h in held]).unique())
            for tag, h in held:
                keep["percentiles"].append(holdings_percentiles(h, pct).assign(**tag))
        print("  holdings percentiles done")

    first = ["universe", "model", "market"]
    cat = {k: pd.concat(v, ignore_index=True) for k, v in keep.items() if v}
    cat["choices"][["universe", "model", "train_markets", "risk_aversion", "epochs", "validation_sharpe"]] \
        .to_csv(out / "choices.csv", index=False)
    cat["scores"][["universe", "model", "risk_aversion", "epochs", "validation_sharpe"]] \
        .to_csv(out / "validation_scores.csv", index=False)
    cat["grid"][first + ["risk_aversion", "epochs", "seed", "year", "n", "sum", "sum_sq", "sum_log"]] \
        .to_csv(out / "grid_yearly.csv.gz", index=False)
    cat["returns"][first + ["seed", "date", "ret", "ret_gross"]].to_csv(out / "model_returns.csv.gz", index=False)
    cat["turnover"][first + ["seed", "year", "turnover"]].to_csv(out / "model_turnover.csv", index=False)
    if "percentiles" in cat:
        cat["percentiles"][first + ["seed", "date", *CHARACTERISTICS]] \
            .to_csv(out / "holdings_percentiles.csv", index=False)
    if "bench_returns" in cat:
        cat["bench_returns"][["universe", "market", "strategy", "date", "ret", "ret_gross"]] \
            .to_csv(out / "benchmark_returns.csv.gz", index=False)
        cat["bench_turnover"][["universe", "market", "strategy", "year", "turnover"]] \
            .to_csv(out / "benchmark_turnover.csv", index=False)
    if "equivariance" in cat:
        cat["equivariance"][["universe", "risk_aversion", "period", "epoch", "seed", "blocks", "error",
                             "perm_distance", "group_distance"]].to_csv(out / "mlp_equivariance.csv", index=False)
    with open(out / "info.json", "w") as f:
        json.dump({**years, "risk_aversions": list(config.VALIDATION_RISK_AVERSIONS),
                   "seeds": sorted(int(s) for s in cat["returns"]["seed"].unique()),
                   "transaction_cost": config.TRANSACTION_COST}, f, indent=1)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
