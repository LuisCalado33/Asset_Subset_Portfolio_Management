"""
Benchmark portfolios, long-only, over the eligible assets of each rebalance:

    ew         equal weight.
    mom        12-1 momentum (sum of log returns over [t-252, t-21)): the PORTFOLIO_SIZE
               assets with the highest score, equally weighted.
    highvol    the PORTFOLIO_SIZE assets with the highest volatility σ_252 (standard
               deviation of the log returns over [t-252, t)), equally weighted.
    lowvol     the PORTFOLIO_SIZE assets with the lowest σ_252, equally weighted.
    high52     the PORTFOLIO_SIZE assets closest to their 52-week high, by the model's
               drawdown feature (p_t − max p, p the log price over the window, with the
               start of the window included), equally weighted. Every asset tied with the
               last one is also held: many assets close at their high on the same day, and
               the tie is not broken with another signal.
    minvar     minimum variance.
    maxsharpe  maximum Sharpe ratio (tangency, r_f = 0).

The sorts use the log returns of the window, as the features. The two optimizers use the
mean μ and the Ledoit-Wolf covariance Σ of its daily simple returns, the returns whose
mean − λ·variance the model is trained on; they are solved with SLSQP.

They are deterministic and run through the same Book as the model, so they share
universe, rebalance dates, buy-and-hold periods and costs.
"""
import numpy as np
from scipy.optimize import minimize

from . import config
from .backtest import Book, last_valid_index, rebalance_sessions

BENCHMARKS = ("ew", "mom", "highvol", "lowvol", "high52", "minvar", "maxsharpe")
ZERO_WEIGHT = 1e-10    # SLSQP leaves residues below ~1e-13 on the assets at the bound w = 0


def top_k(score, k):
    """Equal weights on the k assets with the highest score."""
    w = np.zeros(len(score))
    w[np.argpartition(score, -k)[-k:]] = 1.0 / k
    return w


def top_k_ties(score, k):
    """Equal weights on the k assets with the highest score and on every asset tied with the k-th."""
    held = score >= np.partition(score, -k)[-k]
    return held / held.sum()


def drawdown(window):
    """Drawdown feature of every asset over the window of log returns (T, P): p_t − max p ≤ 0."""
    price = np.cumsum(window, axis=0)
    return price[-1] - np.maximum(price.max(axis=0), 0.0)


def ledoit_wolf_cov(returns):
    """
    Ledoit-Wolf (2004) covariance of the returns (T, P), shrunk towards μ·I:

        Σ* = ρ·(μ·I) + (1 − ρ)·S,   μ = trace(S)/P,   ρ ∈ [0, 1] the optimal intensity,

    with S = XᵀX / T the sample covariance of the centered returns X. Returns (Σ*, ρ).
    """
    X = returns - returns.mean(axis=0, keepdims=True)
    T, P = X.shape
    S = (X.T @ X) / T
    mu = np.trace(S) / P
    d2 = np.sum((S - mu * np.eye(P)) ** 2)
    b2 = ((X ** 2).sum(axis=1) ** 2).sum() / T ** 2 - np.sum(S ** 2) / T
    shrink = 0.0 if d2 == 0 else min(b2, d2) / d2
    return shrink * mu * np.eye(P) + (1.0 - shrink) * S, float(shrink)


def mean_variance_weights(cov, mean, risk_aversion):
    """
    Long-only mean-variance portfolio, max_w wᵀμ − λ·wᵀΣw s.t. Σ_i w_i = 1, w_i ≥ 0
    (SLSQP, from equal weights); with μ = 0, the minimum variance portfolio. Returns
    (w, "qp" | "inexact"): "inexact" if SLSQP does not report convergence, keeping its
    last iterate.

    The objective is divided by λ·(variance of equal weights) + max_i |μ_i|, so that it is
    of order 1 for every λ: the tolerance of SLSQP is absolute, and on daily returns
    (variances ~1e-5) it stops early.
    """
    P = cov.shape[0]
    w0 = np.full(P, 1.0 / P)
    c = 1.0 / (risk_aversion * float(w0 @ cov @ w0) + np.abs(mean).max())
    res = minimize(lambda w: c * float(risk_aversion * (w @ cov @ w) - mean @ w), w0,
                   jac=lambda w: c * (2.0 * risk_aversion * cov @ w - mean),
                   method="SLSQP", bounds=[(0.0, 1.0)] * P,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                 "jac": lambda w: np.ones(P)},),
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.where(res.x > ZERO_WEIGHT, res.x, 0.0)
    s = w.sum()
    return (w / s if s > 0 else w0), ("qp" if res.success else "inexact")


def min_variance_weights(cov):
    """Long-only minimum variance, min_w wᵀΣw s.t. Σ_i w_i = 1, w_i ≥ 0: mean_variance_weights with μ = 0."""
    return mean_variance_weights(cov, np.zeros(cov.shape[0]), 1.0)


def max_sharpe_weights(cov, mean, min_variance):
    """
    Long-only maximum Sharpe ratio with r_f = 0, through the convex reformulation
    (Cornuejols and Tütüncü): min_y yᵀΣy s.t. μᵀy = 1, y ≥ 0, and w = y / Σ_i y_i. Scaled
    to order 1 as mean_variance_weights: y = z / max μ and the objective divided by the
    variance of equal weights.

    Returns (w, status): "qp"; "inexact" if SLSQP does not report convergence (its last
    iterate); or "degenerate" if no mean is positive, with the `min_variance` weights.
    """
    P = cov.shape[0]
    if np.max(mean) <= 0:
        return min_variance, "degenerate"
    j = int(np.argmax(mean))
    m = mean / mean[j]
    c = P * P / float(cov.sum())              # 1 / variance of equal weights
    z0 = np.zeros(P)
    z0[j] = 1.0                               # feasible start: all in the best asset
    res = minimize(lambda z: c * float(z @ cov @ z), z0, jac=lambda z: 2.0 * c * cov @ z,
                   method="SLSQP", bounds=[(0.0, None)] * P,
                   constraints=({"type": "eq", "fun": lambda z: float(m @ z) - 1.0,
                                 "jac": lambda z: m},),
                   options={"maxiter": 1000, "ftol": 1e-12})
    z = np.where(res.x > ZERO_WEIGHT * res.x.max(), res.x, 0.0)
    if z.sum() <= 0:
        return min_variance, "inexact"
    return z / z.sum(), ("qp" if res.success else "inexact")


def benchmark_weights(log_window, simple_window):
    """
    Weights of every benchmark over the eligible assets, from their log and simple returns
    over the feature window (WINDOW, P). Returns ({name: (P,)}, {optimizer: status}, ρ),
    with ρ the Ledoit-Wolf shrinkage intensity.
    """
    P = log_window.shape[1]
    k = min(config.PORTFOLIO_SIZE, P)
    vol = log_window.std(axis=0, ddof=1)
    cov, shrink = ledoit_wolf_cov(simple_window)
    minvar, mv_status = min_variance_weights(cov)
    maxsharpe, ms_status = max_sharpe_weights(cov, simple_window.mean(axis=0), minvar)
    weights = {"ew": np.full(P, 1.0 / P), "mom": top_k(log_window[:-21].sum(axis=0), k),
               "highvol": top_k(vol, k), "lowvol": top_k(-vol, k),
               "high52": top_k_ties(drawdown(log_window), k),
               "minvar": minvar, "maxsharpe": maxsharpe}
    return weights, {"minvar": mv_status, "maxsharpe": ms_status}, shrink


def benchmark_backtest(split):
    """
    Backtest of every benchmark on a test split. Returns ({name: Book.summary()},
    optimizer statuses counted over rebalances, eligible count and Ledoit-Wolf intensity
    per rebalance).
    """
    last_valid = last_valid_index(split.simple)
    n_assets = split.simple.shape[1]
    books = {name: Book(split, last_valid) for name in BENCHMARKS}
    statuses = {"minvar": {"qp": 0, "inexact": 0},
                "maxsharpe": {"qp": 0, "inexact": 0, "degenerate": 0}}
    universe_sizes, shrinkages = [], []
    for t in rebalance_sessions(split):
        candidates = np.flatnonzero(split.eligible[t])
        if len(candidates) == 0:
            raise RuntimeError(f"{split.market}, {split.dates[t].date()}: no eligible asset.")
        universe_sizes.append(len(candidates))
        rows = slice(t - config.WINDOW, t)
        weights, status, shrink = benchmark_weights(split.log[rows, candidates],
                                                    split.simple[rows, candidates])
        shrinkages.append(shrink)
        for name, s in status.items():
            statuses[name][s] += 1
        for name, w in weights.items():
            target = np.zeros(n_assets)
            target[candidates] = w
            books[name].rebalance(t, target)
    return {name: book.summary() for name, book in books.items()}, statuses, universe_sizes, shrinkages
