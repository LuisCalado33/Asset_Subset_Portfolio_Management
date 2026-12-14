"""
Tables and figures of the experiments of the paper, from the results in paper_data/
(written by export_results.py). Used by reproduce_paper.ipynb:

    import paper_figures as pf
    pf.table_3()                     # a table (pandas Styler; .data is the DataFrame)
    pf.figure_6()                    # a matplotlib figure
    pf.use_data("my_paper_data")     # tables and figures of your own export instead

Every figure accepts `path` to save it (e.g. figure_6(path="figure_6.pdf")). The numbers
are net of transaction costs over the test years (2011-2025); for the models, the mean
over seeds of the metric of each seed, with its standard deviation in brackets.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio import analysis as an, config  # noqa: E402
from portfolio.baselines import BENCHMARKS  # noqa: E402

DATA = Path(__file__).resolve().parent / "paper_data"
UNIVERSES = ("pit", "biased")
UNIVERSE_LABELS = {"pit": "Point-in-time universe", "biased": "Biased universe"}
MARKET_LABELS = {"us": "US", "japan": "Japan", "canada": "Canada", "europe": "Europe"}
STRATEGY_LABELS = {"us_model": "Model", "mlp": "MLP", "multi_market": "Multi-market model",
                   "single_market": "Single-market model", "ew": "Equally weighted", "mom": "Momentum 12-1",
                   "highvol": "High volatility", "lowvol": "Low volatility", "high52": "52-week high",
                   "minvar": "Minimum variance", "maxsharpe": "Maximum Sharpe"}
COLORS = {"us_model": "#2a78d6", "ew": "#eb6834", "multi_market": "#6250d6", "single_market": "#e34948",
          "mlp": "#52514e"}
TEXT_PRIMARY, TEXT_SECONDARY = "#0b0b0b", "#52514e"
TEXT_WIDTH, COLUMN_WIDTH = 7.0, 3.3      # inches: full-width and one-column figures of the paper
# (metric, header, decimals, scale) of the tables of results
COLUMNS = [("sharpe", "Sharpe", 2, 1), ("ann_return", "Return (%)", 1, 100), ("ann_vol", "Volatility (%)", 1, 100),
           ("max_drawdown", "Max. drawdown (%)", 1, 100), ("turnover", "Turnover", 1, 1)]


# ── Data ──────────────────────────────────────────────────────────────────────────────

def use_data(path):
    """Read the tables and figures from another export of export_results.py."""
    global DATA
    DATA = Path(path)
    load.cache_clear()


@lru_cache(maxsize=None)
def load(name):
    """A file of paper_data/ (model_returns, choices, ...), as a DataFrame."""
    for ext in (".csv.gz", ".csv"):
        path = DATA / f"{name}{ext}"
        if path.exists():
            df = pd.read_csv(path)
            return df.assign(date=pd.to_datetime(df["date"])) if "date" in df else df
    raise FileNotFoundError(f"{DATA / name}.csv[.gz]: run export_results.py first.")


def info():
    """Test years, validation years, λ of the validation, seeds and transaction cost."""
    with open(DATA / "info.json") as f:
        return json.load(f)


def _model(model, market):
    """In the US, the single-market model is the US model."""
    return "us_model" if model == "single_market" and market == "us" else model


def model_series(universe, model, market, col="ret"):
    """date × seed matrix of the daily returns of a model in a market."""
    r = load("model_returns")
    r = r[(r["universe"] == universe) & (r["model"] == _model(model, market)) & (r["market"] == market)]
    return r.pivot_table(index="date", columns="seed", values=col, aggfunc="first").sort_index()


def benchmark_series(universe, strategy, market, col="ret"):
    """Daily returns of a benchmark in a market, indexed by date."""
    r = load("benchmark_returns")
    r = r[(r["universe"] == universe) & (r["strategy"] == strategy) & (r["market"] == market)]
    return r.set_index("date")[col].sort_index()


def _turnover(name, universe, market, key, value):
    t = load(name)
    return t[(t["universe"] == universe) & (t["market"] == market) & (t[key] == value)]


def seed_metrics(universe, model, market):
    """seed × metric table of a model in a market, with its mean annual turnover."""
    per_seed = an.seed_metrics(model_series(universe, model, market))
    per_seed["turnover"] = _turnover("model_turnover", universe, market, "model",
                                     _model(model, market)).groupby("seed")["turnover"].mean()
    return per_seed


def benchmark_metrics(universe, strategy, market):
    """Metrics of a benchmark in a market, with its mean annual turnover."""
    m = pd.Series(an.series_metrics(benchmark_series(universe, strategy, market)))
    m["turnover"] = _turnover("benchmark_turnover", universe, market, "strategy", strategy)["turnover"].mean()
    return m


# ── Tables ────────────────────────────────────────────────────────────────────────────

def _num(x, decimals):
    """x rounded, without a minus sign when it rounds to zero."""
    if not np.isfinite(x):
        return ""
    s = f"{abs(x):,.{decimals}f}"
    return f"−{s}" if round(x, decimals) < 0 else s


def _cell(mean, sd, decimals):
    return _num(mean, decimals) if not np.isfinite(sd) else f"{_num(mean, decimals)} ({_num(sd, decimals)})"


def _block(universe, market, models):
    """{strategy: (mean, sd)} of the models and the benchmarks in a market; sd is NaN for the benchmarks."""
    rows = {}
    for k in models:
        per_seed = seed_metrics(universe, k, market)
        rows[k] = (per_seed.mean(), per_seed.std())
    for k in BENCHMARKS:
        m = benchmark_metrics(universe, k, market)
        rows[k] = (m, pd.Series(np.nan, index=m.index))
    return rows


def _average(universe, markets, models):
    """The mean over markets of every metric: for a model, of each seed, then over seeds."""
    rows = {}
    for k in models:
        per_seed = sum(seed_metrics(universe, k, m) for m in markets) / len(markets)
        rows[k] = (per_seed.mean(), per_seed.std())
    for k in BENCHMARKS:
        mean = sum(benchmark_metrics(universe, k, m) for m in markets) / len(markets)
        rows[k] = (mean, pd.Series(np.nan, index=mean.index))
    return rows


def _metrics_table(blocks, first_column):
    """Table of named blocks of strategies, with the highest Sharpe ratio of each block in bold."""
    rows, bold = [], []
    for title, block in blocks.items():
        best = max(m["sharpe"] for m, _ in block.values())
        for n, (k, (mean, sd)) in enumerate(block.items()):
            rows.append([title if n == 0 else "", STRATEGY_LABELS[k]]
                        + [_cell(mean[c] * s, sd[c] * s, d) for c, _, d, s in COLUMNS])
            bold.append(np.isclose(mean["sharpe"], best))
    df = pd.DataFrame(rows, columns=[first_column, "Strategy"] + [h for _, h, _, _ in COLUMNS])
    return df.style.hide(axis="index").apply(
        lambda col: ["font-weight: bold" if b else "" for b in bold], subset=["Sharpe"])


def table_3():
    """Table 3: results in the US, point-in-time universe (with the MLP) and biased universe."""
    models = {"pit": ("us_model", "mlp"), "biased": ("us_model",)}
    return _metrics_table({UNIVERSE_LABELS[u]: _block(u, "us", models[u]) for u in UNIVERSES}, "Universe")


def table_4():
    """Table 4: percentile of the model's holdings within the eligible universe, in the US."""
    p = load("holdings_percentiles")
    rows = []
    for u in UNIVERSES:
        h = p[(p["universe"] == u) & (p["model"] == "us_model") & (p["market"] == "us")]
        per_seed = h.groupby("seed")[["sigma_252", "rho_avg", "m_252_21"]].mean()
        mean, sd = per_seed.mean(), per_seed.std()
        rows.append([UNIVERSE_LABELS[u].removesuffix(" universe")] + [_cell(mean[c], sd[c], 0) for c in mean.index])
    return pd.DataFrame(rows, columns=["Universe", "Volatility", "Correlation", "Momentum"]).style.hide(axis="index")


def table_5():
    """Table 5: the US model applied without retraining to Japan, Canada and Europe."""
    markets = ("japan", "canada", "europe")
    blocks = {MARKET_LABELS[m]: _block("pit", m, ("us_model",)) for m in markets}
    blocks["Average"] = _average("pit", markets, ("us_model",))
    return _metrics_table(blocks, "Market")


def table_6():
    """Table 6: multi-market model, single-market model and benchmarks in each market."""
    markets, models = ("us", "japan", "canada", "europe"), ("multi_market", "single_market")
    blocks = {MARKET_LABELS[m]: _block("pit", m, models) for m in markets}
    blocks["Average"] = _average("pit", markets, models)
    return _metrics_table(blocks, "Market")


def table_7():
    """Table 7: fixed hyperparameters (portfolio/config.py) and the candidates of the validation."""
    epochs = sorted(load("validation_scores").query("model == 'us_model'")["epochs"].unique())
    rows = [("Data and samples", "Feature window, W", f"{config.WINDOW} sessions"),
            ("", "Holding and rebalancing period, H", f"{config.HORIZON} sessions"),
            ("", "Subset size, N", f"{config.GROUP_SIZE} assets"),
            ("", "Subsets for the normalization scale", f"{config.SCALE_GROUPS:,} per block"),
            ("Architecture", "Hidden layers and width", f"{config.HIDDEN_LAYERS} layer of {config.WIDTH} units"),
            ("", "Aggregation and activation", "maximum, GELU"),
            ("Training", "Optimizer and learning rate", f"Adam, constant {config.LEARNING_RATE:g}"),
            ("", "Batch size", f"{config.BATCH_SIZE} subsets"),
            ("", "Epoch", f"{config.SAMPLES_PER_EPOCH:,} samples ({config.SAMPLES_PER_EPOCH // config.BATCH_SIZE} steps)"),
            ("", "Seeds", ", ".join(map(str, info()["seeds"]))),
            ("Evaluation", "Ensemble subsets, S", f"{config.EVAL_SAMPLES:,} per rebalancing"),
            ("", "Final portfolio size, K", f"{config.PORTFOLIO_SIZE} assets"),
            ("", "Transaction cost", f"{config.TRANSACTION_COST * 1e4:g} bp per unit of turnover"),
            ("Validation candidates", "Risk aversion, λ", "{" + ", ".join(f"{x:g}" for x in info()["risk_aversions"]) + "}"),
            ("", "Training epochs", "{" + ", ".join(f"{e:,}" for e in epochs) + "}")]
    return pd.DataFrame(rows, columns=["", "Hyperparameter", "Value"]).style.hide(axis="index")


def table_8():
    """Table 8: risk aversion λ and number of epochs chosen by each model in validation."""
    c = load("choices").set_index(["universe", "model"])
    models = [("pit", "us_model", "US model", "1 and 2", "US"),
              ("biased", "us_model", "US model, biased universe", "1", "US, biased universe"),
              ("pit", "mlp", "MLP (ablation)", "1", "US"),
              ("pit", "single_market_japan", "Single-market model, Japan", "3", "Japan"),
              ("pit", "single_market_canada", "Single-market model, Canada", "3", "Canada"),
              ("pit", "single_market_europe", "Single-market model, Europe", "3", "Europe"),
              ("pit", "multi_market", "Multi-market model", "3", "Average of the four markets")]
    rows = [[label, experiments, chosen_on, f"{c.loc[(u, m), 'risk_aversion']:g}", f"{int(c.loc[(u, m), 'epochs']):,}",
             f"{c.loc[(u, m), 'validation_sharpe']:.2f}"]
            for u, m, label, experiments, chosen_on in models if (u, m) in c.index]
    return pd.DataFrame(rows, columns=["Model", "Experiments", "Selected on", "λ", "Epochs",
                                       "Validation Sharpe"]).style.hide(axis="index")


# ── Figures ───────────────────────────────────────────────────────────────────────────

def paper_style():
    """Matplotlib defaults of the figures of the paper."""
    plt.rcParams.update({
        "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ad",
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "lines.linewidth": 1.6,
        "legend.frameon": False, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "axes.titlecolor": TEXT_PRIMARY,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def _finish(fig, path):
    """Saves the figure if asked and returns it (closed, so that the notebook shows it once)."""
    if path:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return fig


def wealth(universe, strategy, market):
    """
    Value of 1 invested at the end of each month, from 1 the day before the first return:
    for a model, the mean over seeds of the value of each seed's portfolio.
    """
    if strategy in STRATEGY_LABELS and strategy not in BENCHMARKS:
        w = (1.0 + model_series(universe, strategy, market).fillna(0.0)).cumprod().mean(axis=1)
    else:
        w = (1.0 + benchmark_series(universe, strategy, market)).cumprod()
    start = pd.Series([1.0], index=[w.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, w.resample("ME").last().dropna()])


def yearly_return(series):
    """Compounded return of every calendar year of a daily series."""
    s = pd.Series(series).dropna()
    return (1.0 + s).groupby(s.index.year.rename("year")).prod() - 1.0


def yearly_sharpe(series):
    return an.yearly_metric(series, "sharpe")


def figure_6(path=None):
    """Figure 6: value of 1 invested in the model and in the equally weighted portfolio, US."""
    paper_style()
    years = info()["years"]
    style, width = {"pit": "-", "biased": (0, (4, 1.5))}, {"us_model": 1.4, "ew": 1.0}
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.0))
    for u in UNIVERSES:
        for k in ("us_model", "ew"):
            w = wealth(u, k, "us")
            ax.plot(w.index, w.values, color=COLORS[k], ls=style[u], lw=width[k], zorder=3 if k == "us_model" else 2,
                    label=f"{STRATEGY_LABELS[k]}, {UNIVERSE_LABELS[u].removesuffix(' universe').lower()}")
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ax.yaxis.set_major_locator(FixedLocator([t for t in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if low <= t <= high]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Portfolio value")
    ax.xaxis.set_major_locator(FixedLocator([mdates.date2num(pd.Timestamp(f"{y}-01-01")) for y in years[::2]]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp(f"{years[0]}-01-01") - pd.Timedelta(days=30),
                pd.Timestamp(f"{years[-1]}-12-31") + pd.Timedelta(days=30))
    ax.legend(loc="upper left", ncol=2, handlelength=2.6, columnspacing=1.8)
    return _finish(fig, path)


def figure_7(path=None):
    """Figure 7: year-by-year return and Sharpe ratio of the model minus the equally weighted portfolio, US."""
    paper_style()
    years = info()["years"]
    metrics = [(yearly_return, "Return difference (pp)", 100), (yearly_sharpe, "Sharpe ratio difference", 1)]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(TEXT_WIDTH, 3.8),
                             gridspec_kw={"hspace": 0.18, "wspace": 0.05})
    for col, u in enumerate(UNIVERSES):
        for row, (f, ylabel, scale) in enumerate(metrics):
            ax = axes[row, col]
            diff = scale * (model_series(u, "us_model", "us").apply(f).mean(axis=1) - f(benchmark_series(u, "ew", "us")))
            ax.bar(diff.index, diff.values, width=0.72, zorder=2,
                   color=[COLORS["us_model" if d > 0 else "ew"] for d in diff])
            ax.axhline(0.0, color=TEXT_SECONDARY, lw=0.6, zorder=3)
            ax.text(0.01, 0.96, f"Model wins {(diff > 0).sum()}/{len(diff)} years", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=TEXT_SECONDARY)
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"({'ab'[col]}) {UNIVERSE_LABELS[u]}", loc="left")
    for row in range(2):
        low, high = axes[row, 0].get_ylim()
        axes[row, 0].set_ylim(low, high + 0.2 * (high - low))
    axes[-1, 0].set_xticks(years[::3])
    axes[-1, 0].set_xticks(years, minor=True)
    axes[-1, 0].set_xlim(years[0] - 0.6, years[-1] + 0.6)
    fig.legend(handles=[Patch(color=COLORS[k], label=f"{STRATEGY_LABELS[k]} wins") for k in ("us_model", "ew")],
               loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=2, handlelength=1.2, columnspacing=1.6)
    return _finish(fig, path)


def figure_8(path=None):
    """
    Figure 8: equivariance error of the MLP during training, at the λ it chooses (US,
    point-in-time), on PROBE_GROUPS groups of the test year of each block under
    PROBE_PERMUTATIONS orderings; mean over blocks and seeds, ± one standard deviation over seeds.
    """
    paper_style()
    lam = load("choices").set_index(["universe", "model"]).loc[("pit", "mlp"), "risk_aversion"]
    e = load("mlp_equivariance")
    e = e[(e["universe"] == "pit") & (e["risk_aversion"] == lam) & (e["period"] == "test")]
    s = e.pivot(index="epoch", columns="seed", values="error").sort_index()
    mean, sd, last = s.mean(axis=1), s.std(axis=1).fillna(0.0), int(s.index.max())     # sd 0 with one seed
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.3))
    ax.fill_between(s.index, mean - sd, mean + sd, color=COLORS["mlp"], alpha=0.2, lw=0)
    ax.plot(s.index, mean, color=COLORS["mlp"], lw=1.2, label="MLP")
    ax.axhline(0, color=COLORS["us_model"], lw=1.2, zorder=3, label="Deep Sets")
    ticks = [0, 1, 10, 100, 1000, last]
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, last)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_ylim(-0.05, 1.05 * (mean + sd).max())
    ax.set_xlabel("Training epochs")
    ax.set_ylabel(r"Equivariance error $\delta_{\mathrm{eq}}$")
    ax.legend(loc="lower left", handlelength=2.2)
    return _finish(fig, path)


def figure_9(path=None):
    """Figure 9: year-by-year Sharpe ratio of the multi- and single-market models minus equally weighted."""
    paper_style()
    years = info()["years"]
    models, width = ("multi_market", "single_market"), 0.38
    short = {"multi_market": "Multi-market", "single_market": "Single-market", "ew": "equally weighted"}
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(TEXT_WIDTH, 4.0),
                             gridspec_kw={"hspace": 0.22, "wspace": 0.05})
    for i, (ax, market) in enumerate(zip(axes.flat, ("us", "japan", "canada", "europe"))):
        ew = yearly_sharpe(benchmark_series("pit", "ew", market))
        sharpe = {k: model_series("pit", k, market).apply(yearly_sharpe).mean(axis=1) for k in models}
        for j, k in enumerate(models):
            diff = sharpe[k] - ew
            ax.bar(diff.index + (j - 0.5) * width, diff.values, width=width, color=COLORS[k], zorder=2)
        ax.axhline(0.0, color=TEXT_SECONDARY, lw=0.6, zorder=3)
        n = len(ew)
        lines = [f"{short[k]} beats {short['ew']}: {(sharpe[k] > ew).sum()}/{n}" for k in models]
        lines.append(f"Multi-market beats single-market: {(sharpe['multi_market'] > sharpe['single_market']).sum()}/{n}")
        ax.text(0.01, 0.96, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=7,
                color=TEXT_SECONDARY, linespacing=1.3)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({'abcd'[i]}) {MARKET_LABELS[market]}", loc="left")
        if i % 2 == 0:
            ax.set_ylabel("Sharpe ratio difference")
    low, high = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(low, high + 0.3 * (high - low))
    axes[-1, 0].set_xticks(years[::3])
    axes[-1, 0].set_xticks(years, minor=True)
    axes[-1, 0].set_xlim(years[0] - 0.6, years[-1] + 0.6)
    fig.legend(handles=[Patch(color=COLORS[k], label=f"{short[k]} − {short['ew']}") for k in models],
               loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=2, handlelength=1.2, columnspacing=1.6)
    return _finish(fig, path)
