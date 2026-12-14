"""
Realistic walk-forward backtest of a test split (one calendar year of one market).

The portfolio is rebalanced every HORIZON sessions from the first session of the year;
the last period of the year is shorter. At each rebalance t the universe is the set of
assets eligible at t, the new portfolio is held without trading until the next rebalance
(its weights drift with prices; a missing return counts as 0, see data.holding_returns),
and the cost TRANSACTION_COST × turnover is charged on the first day of the period.
Turnover is Σ_i |w_target,i − w_drifted,i|, purchases plus sales against the drifted
weights of the previous period; the year starts in cash, so the first turnover is 1.
Selling an asset that is no longer quoted is also charged.

The model portfolio is an ensemble (`ensemble_backtest`); the benchmarks are in
baselines.py. Both use `Book`, so they share universe, dates, holding and costs.
"""
import numpy as np
import torch

from . import config
from .data import holding_returns
from .features import compute_features


def rebalance_sessions(split):
    """Rebalance positions in a test split: every HORIZON sessions from the first test day."""
    return range(config.WINDOW, split.log.shape[0], config.HORIZON)


def buy_and_hold_period(future, weights):
    """
    Daily returns of holding `weights` (P,) over a period with returns `future` (H, P),
    without trading: with V_h = Σ_i w_i Π_{s≤h} (1 + r_{i,s}), the return of day h is
    V_h / V_{h−1} − 1. Also returns the weights at the end of the period, the ones the
    next rebalance starts from.
    """
    growth = np.cumprod(1.0 + future, axis=0)
    value = growth @ weights
    daily = np.empty(len(value))
    daily[0] = value[0] - 1.0
    daily[1:] = value[1:] / value[:-1] - 1.0
    end = weights * growth[-1]
    total = end.sum()
    return daily, (end / total if total > 0 else weights)


def daily_metrics(daily):
    """Annualized Sharpe and Sortino (no risk-free rate) and total return of a daily series."""
    r = np.asarray(daily, dtype=np.float64)
    downside = np.sqrt((np.minimum(r, 0.0) ** 2).mean() + 1e-12)
    ann = np.sqrt(config.PERIODS_PER_YEAR)
    return {"sharpe": float(r.mean() / (r.std(ddof=1) + 1e-12) * ann),
            "sortino": float(r.mean() / downside * ann),
            "total_return": float(np.prod(1.0 + r) - 1.0)}


def last_valid_index(matrix):
    """Per asset, the row of its last non-NaN value in `matrix` (−1 if none)."""
    valid = ~np.isnan(matrix)
    last = matrix.shape[0] - 1 - np.argmax(valid[::-1], axis=0)
    return np.where(valid.any(axis=0), last, -1)


class Book:
    """
    One strategy along the rebalances of a test split: net and gross daily returns,
    turnover, holdings and how much weight reached a rebalance in assets that were not
    quoted at t−1 and are sold at their last price:
      delisted  — never quoted again in the split;
      suspended — quoted again later (the sale is somewhat optimistic).
    """

    def __init__(self, split, last_valid, cost=config.TRANSACTION_COST):
        self.split = split
        self.last_valid = last_valid
        self.cost = cost
        self.weights = np.zeros(split.simple.shape[1])
        self.net, self.gross, self.turnovers, self.holdings, self.exits = [], [], [], [], []

    def rebalance(self, t, target):
        """Moves to the `target` weights (vector over all the assets of the split) at t."""
        unquoted = (self.weights > 0) & np.isnan(self.split.simple[t - 1])
        delisted = unquoted & (self.last_valid < t)
        suspended = unquoted & (self.last_valid >= t)
        self.exits.append((self.weights[delisted].sum(), delisted.sum(),
                           self.weights[suspended].sum(), suspended.sum()))

        turnover = float(np.abs(target - self.weights).sum())
        gross, self.weights = buy_and_hold_period(
            holding_returns(self.split.simple[t:t + config.HORIZON]), target)
        net = gross.copy()
        net[0] -= self.cost * turnover

        held = np.flatnonzero(target)
        self.holdings.append((t, held, target[held]))
        self.turnovers.append(turnover)
        self.gross.extend(gross.tolist())
        self.net.extend(net.tolist())

    def summary(self):
        net, gross = np.asarray(self.net), np.asarray(self.gross)
        exits = np.asarray(self.exits, dtype=np.float64).reshape(-1, 4)
        out = {"daily": net, "daily_gross": gross, **daily_metrics(net),
               **{f"gross_{k}": v for k, v in daily_metrics(gross).items()},
               "avg_turnover": float(np.mean(self.turnovers)),
               "turnovers": [float(x) for x in self.turnovers],
               "delisted_weight_total": float(exits[:, 0].sum()),
               "delisted_events": int(exits[:, 1].sum()),
               "suspended_weight_total": float(exits[:, 2].sum()),
               "suspended_events": int(exits[:, 3].sum()),
               "holdings": self.holdings}
        return out


def random_groups(rng, n_groups, n_candidates, size):
    """(n_groups, size) indices in [0, n_candidates): groups without replacement, random order."""
    keys = rng.random((n_groups, n_candidates))
    chosen = np.argpartition(keys, size - 1, axis=1)[:, :size]
    order = np.argsort(np.take_along_axis(keys, chosen, axis=1), axis=1)
    return np.take_along_axis(chosen, order, axis=1)


def prune(scores, candidates, n_assets, portfolio_size=config.PORTFOLIO_SIZE):
    """The `portfolio_size` candidates with the highest score, renormalized, as a vector over all assets."""
    k = min(portfolio_size, len(candidates))
    top = np.argpartition(scores, -k)[-k:]
    weights = np.zeros(n_assets)
    weights[candidates[top]] = scores[top] / scores[top].sum()
    return weights


def ensemble_backtest(models, scale, split, seed, eval_samples=config.EVAL_SAMPLES,
                      batch_size=config.EVAL_BATCH_SIZE):
    """
    Backtest of the ensemble portfolio of each model on a test split. At each rebalance:

      1. the universe is the set of eligible assets;
      2. `eval_samples` random groups of GROUP_SIZE eligible assets are drawn, each model
         weights every group, and the weights of each asset are added up over groups;
      3. the PORTFOLIO_SIZE assets with the largest total are kept and renormalized.

    All models see the same groups (drawn with `seed`), so their results are paired.

    Returns, per model, Book.summary() with the eligible count at each rebalance in
    "universe_sizes".
    """
    for m in models:
        m.eval()
    rng = np.random.default_rng(seed)
    last_valid = last_valid_index(split.simple)
    n_assets = split.simple.shape[1]
    books = [Book(split, last_valid) for _ in models]
    universe_sizes = []

    with torch.no_grad():
        for t in rebalance_sessions(split):
            candidates = np.flatnonzero(split.eligible[t])
            n_cand = len(candidates)
            if n_cand < config.GROUP_SIZE:
                raise RuntimeError(f"{split.market}, {split.dates[t].date()}: only {n_cand} "
                                   f"eligible assets (< group of {config.GROUP_SIZE}).")
            universe_sizes.append(n_cand)
            window = split.log[t - config.WINDOW:t, candidates].T          # (n_cand, WINDOW)

            totals = np.zeros((len(models), n_cand))
            for s in range(0, eval_samples, batch_size):
                groups = random_groups(rng, min(batch_size, eval_samples - s), n_cand, config.GROUP_SIZE)
                x = torch.from_numpy(scale.apply(compute_features(window[groups].transpose(0, 2, 1))))
                for k, m in enumerate(models):
                    w = m(x).numpy().astype(np.float64)
                    totals[k] += np.bincount(groups.ravel(), w.ravel(), minlength=n_cand)

            for k, book in enumerate(books):
                book.rebalance(t, prune(totals[k], candidates, n_assets))

    return [{**book.summary(), "universe_sizes": list(universe_sizes)} for book in books]
