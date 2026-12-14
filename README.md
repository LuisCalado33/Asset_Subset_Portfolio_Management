# Beyond the fixed universe: permutation-equivariant portfolio networks trained on random asset subsets

Code and results of the paper *Beyond the fixed universe: training permutation-equivariant
portfolio networks on random asset subsets*.

A small Deep Sets network receives the features of a random subset of N = 20 assets and
returns long-only portfolio weights. It is trained end-to-end on random subsets of the
assets eligible at each date, which multiplies the training samples without synthesizing
any data; at evaluation time the portfolio averages the weights given to 100,000 random
subsets and keeps the 20 assets with the largest weight. Because the network does not
depend on the identity or the number of the assets, the same model handles a universe that
changes every day (point-in-time index membership), can be applied without retraining to
markets it has never seen, and can be trained on several markets at once. The experiments
use four markets (S&P 500, Nikkei 225, S&P/TSX Composite and STOXX Europe 600), daily total
returns from 2001 to 2025 and a walk-forward protocol with validation years 2006-2010 and
test years 2011-2025.

## Contents

| Path | Contents |
|---|---|
| `portfolio/` | The method: `config` (fixed settings), `data` (panels, point-in-time universe, walk-forward), `features` (15 features and their historical scale), `sampling` (random subsets), `models` (Deep Sets and the flat MLP), `training` (buy-and-hold mean-variance objective), `backtest` (ensemble backtest with costs), `baselines` (benchmarks), `equivariance` (equivariance error), `analysis` (metrics and choice of λ and epochs on the validation years). |
| `train_portfolio.py` | Trains and backtests one walk-forward block, on a grid of risk aversions λ and epoch counts at once. |
| `benchmarks.py` | The seven benchmark portfolios of one market and block. |
| `run_experiments.py` | The experiments of the paper as a list of independent tasks, run locally (in parallel) or printed for any scheduler. |
| `export_results.py` | Chooses λ and epochs of every model on the validation years and exports the test results to `paper/paper_data/`. |
| `evaluate_pretrained.py` | Backtests the published trained models on any panel, without training. |
| `paper/` | `reproduce_paper.ipynb` (tables and figures of the experiments), `paper_figures.py` (their code) and `paper_data/` (the published results). |
| `data_pipeline/` | Download of the data from Refinitiv/LSEG Eikon and cleaning (needs a license), and synthetic panels in the same format. |
| `tests/` | Checks of the method on synthetic data. |

## Installation

Python 3.11 or later (tested with 3.13) and the packages of `requirements.txt`:

```bash
pip install -r requirements.txt
```

A CPU is enough. The download of the data also needs `requirements-eikon.txt` and a
Refinitiv/LSEG Workspace session (see `data_pipeline/README.md`).

## Usage

### 1. Tables and figures of the paper (no data needed)

```bash
jupyter notebook paper/reproduce_paper.ipynb
```

The notebook rebuilds Tables 3-8 and Figures 6-9 from `paper/paper_data/`; it is
stored with its outputs, so it can also be read directly on GitHub.

### 2. The method on other data

The model reads, for each market, a panel of daily total returns and the membership of
its index (format in `data_pipeline/README.md`); any data source works. To try it without
data, generate synthetic panels:

```bash
python -m data_pipeline.synthetic --out data/synthetic
python train_portfolio.py --data_dir data/synthetic --block_id 5 --seed 111 \
    --train_markets us --test_markets all --risk_aversion 1,10 --epochs 2,4 \
    --eval_samples 2000 --out_dir results/synthetic
```

`train_portfolio.py --help` lists the options: architecture, training and test markets
(train on several at once with `--train_markets all`), grid of λ and epochs, seeds, and
size of the ensemble. The trained models of the paper can be applied to other markets
or periods with `evaluate_pretrained.py`.

### 3. The experiments of the paper from scratch (needs an Eikon license)

```bash
# Data: point-in-time universe of the four markets and biased universe of the US
python -m data_pipeline.download --universe pit
python -m data_pipeline.download_fx
python -m data_pipeline.clean --universe pit
python -m data_pipeline.download --universe biased --market us
python -m data_pipeline.clean --universe biased --market us

# Experiments: a smoke test of every experiment, then the whole paper
python run_experiments.py --experiment paper --universe pit,biased --quick --jobs 8
python run_experiments.py --experiment paper --universe pit,biased --jobs 8

# Choice of λ and epochs on the validation years, export, and the notebook of step 1
python export_results.py
```

`run_experiments.py --list` prints one command per task, to run them on a cluster
(`--task i` runs task i, e.g. a SLURM array index). Finished tasks are skipped, so an
interrupted run resumes by launching the same command.

| Experiment | `--experiment` | Model | Paper |
|---|---|---|---|
| 1. Single market | `us_model`, `benchmarks` | Deep Sets trained and tested in the US, in both universes, against seven benchmarks | Tables 3-4, Figures 6-7 |
| 1. Architecture ablation | `mlp` | Flat MLP of the same width and depth, and its equivariance error during training | Table 3, Figure 8 |
| 2. Transfer | `us_model` | The US model tested without retraining in Japan, Canada and Europe | Table 5 |
| 3. Multi-market training | `multi_market`, `single_market` | One model trained on the four markets, against a model trained in each market | Table 6, Figure 9 |

Every model is trained in each of the 20 walk-forward blocks (test years 2006-2025) with
five seeds, on the grid λ ∈ {0, 0.1, 1, 10, 100} × epochs ∈ {10, 25, 50, 100, 200, 400,
800, 1600}. Each model then uses the grid point with the best Sharpe ratio over the
validation years 2006-2010 (mean over seeds, among λ ∈ {1, 10, 100}) in every test year,
2011-2025. The fixed settings (window, holding period, subset size, architecture, training
and evaluation) are in `portfolio/config.py`.

## Data and published results

The daily returns and the index compositions come from Refinitiv/LSEG Eikon under a
license that does not allow their distribution, so neither the raw data nor the clean
panels are in the repository; `data_pipeline/` rebuilds them with a license. What is
published in `paper/paper_data/` (CC BY 4.0) contains only portfolio-level series: the
daily returns and turnover of every model and benchmark over the test years, the
validation results of the whole grid, the percentiles of the model's holdings within the
eligible universe, the equivariance error of the MLP and the weights of the trained
models. No file identifies an asset or the composition of an index.

## Tests

```bash
python -m unittest discover tests
```

They check the method on synthetic data: features against a direct implementation, the
training objective against the backtest, equivariance and number of parameters, the
eligibility rule, the choice of λ and epochs, and the benchmarks.

## Citation and license

Please cite the paper if you use this code or these results (see `CITATION.cff`). The
code is under the MIT license (`LICENSE`) and the results in `paper/paper_data/` under
CC BY 4.0.
