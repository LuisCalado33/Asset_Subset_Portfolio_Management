# Results of the paper

The results behind the tables and figures of the experiments, written by
`export_results.py` from the outputs of `run_experiments.py`. They are portfolio-level
series only: no file identifies an asset, its returns or the composition of an index on
any date. The holdings of the model enter only through their percentiles within the
eligible universe (`holdings_percentiles.csv`).

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (the code of the
repository is under the MIT license).

## Keys

| Column | Values |
|---|---|
| `universe` | `pit` (point-in-time) or `biased` (current constituents with a complete history) |
| `model` | `us_model` (trained in the US; Experiments 1 and 2), `single_market` (trained and tested in one market; Experiment 3; in the US it is `us_model`), `multi_market` (trained on the four markets; Experiment 3), `mlp` (flat network of the architecture ablation; Experiment 1) |
| `market` | `us` (S&P 500), `japan` (Nikkei 225), `canada` (S&P/TSX Composite), `europe` (STOXX Europe 600, in EUR) |
| `strategy` | benchmarks: `ew`, `mom`, `highvol`, `lowvol`, `high52`, `minvar`, `maxsharpe` |
| `seed` | 111, 222, 333, 444, 555 |

Returns are daily and in local currency; `ret` is net of transaction costs (5 bp per unit
of turnover) and `ret_gross` before them. Turnover is purchases plus sales over a year, as
a multiple of the portfolio value, without the initial purchase of each year.

## Files

| File | Contents |
|---|---|
| `info.json` | Test years (2011-2025), validation years (2006-2010), the λ the validation chooses from, seeds and transaction cost. |
| `choices.csv` | λ and number of epochs chosen by each model on its validation Sharpe ratio (mean over seeds), with that Sharpe ratio (Table 8). `model` names the single-market models by market, e.g. `single_market_japan`. |
| `validation_scores.csv` | Validation Sharpe ratio of every grid point each model chooses from. |
| `grid_yearly.csv.gz` | For every grid point (λ × epochs), seed, market and year, validation and test: number `n`, `sum`, `sum_sq` and `sum_log` (of log(1 + r)) of the daily net returns. Enough to recompute the validation choice and the annual Sharpe ratio or return of any grid point. |
| `model_returns.csv.gz` | Daily returns of each model at its chosen grid point, per seed, over the test years. |
| `model_turnover.csv` | Annual turnover of each model, per seed and test year. |
| `benchmark_returns.csv.gz` | Daily returns of the benchmarks over the test years. |
| `benchmark_turnover.csv` | Annual turnover of the benchmarks, per test year. |
| `holdings_percentiles.csv` | At each rebalance of the test years and per seed: the percentile (0-100) of the model's holdings within the eligible universe of that day, averaged with the portfolio weights, on six characteristics measured over the previous 252 sessions: annualized volatility `sigma_252`, `beta` and idiosyncratic volatility `sigma_idio` against the equally weighted universe, average correlation with the other eligible assets `rho_avg`, 12-1 momentum `m_252_21` and log distance below the 52-week high `dist_high` (Table 4). |
| `mlp_equivariance.csv` | Equivariance error of the MLP per λ, probe period (`train`, `test`), epoch and seed, mean over the `blocks` walk-forward blocks, with its numerator `perm_distance` and denominator `group_distance` (Figure 8). |
| `models/<universe>_<model>[_<market>].pt` | Weights of each model at its chosen grid point, for every seed and block (0-19), with the feature scale of the block. Load with `torch.load(path, weights_only=True)`; `evaluate_pretrained.py` backtests them on any panel. |
