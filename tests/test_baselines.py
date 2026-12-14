"""
Checks of the benchmark portfolios (portfolio/baselines.py) on synthetic data:

    python -m unittest tests.test_baselines
"""
import unittest

import numpy as np
import pandas as pd

from portfolio import config
from portfolio.baselines import (BENCHMARKS, benchmark_backtest, benchmark_weights, drawdown, ledoit_wolf_cov,
                                 max_sharpe_weights, mean_variance_weights, min_variance_weights, top_k_ties)
from portfolio.data import Split, eligibility_matrix
from portfolio.features import compute_features


def factor_returns(T, P, seed=0):
    """Daily simple returns with a market factor, betas and a spread of means."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.01, (T, 1))
    return (market * rng.uniform(0.5, 1.5, P) + rng.normal(0.0, 0.015, (T, P))
            + rng.normal(0.0003, 0.0005, P))


def kkt_gap(cov, mean, risk_aversion, w, tol=1e-6):
    """
    Optimality of w for max wᵀμ − λ·wᵀΣw on the simplex: the gradient g = 2λΣw − μ is
    equal on the held assets and not lower elsewhere. Returns (spread on the support,
    largest violation off it), relative to the size of g.
    """
    g = 2.0 * risk_aversion * cov @ w - mean
    held = w > tol
    scale = np.abs(g).max()
    spread = (g[held].max() - g[held].min()) / scale
    violation = max(0.0, g[held].max() - g[~held].min()) / scale if (~held).any() else 0.0
    return spread, violation


class TestLedoitWolf(unittest.TestCase):
    def test_shrinks_the_sample_covariance(self):
        r = factor_returns(80, 30)
        cov, shrink = ledoit_wolf_cov(r)
        S = np.cov(r.T, bias=True)
        self.assertTrue(0.0 < shrink < 1.0)
        off = ~np.eye(30, dtype=bool)
        np.testing.assert_allclose(cov[off], (1.0 - shrink) * S[off], rtol=1e-10)
        self.assertAlmostEqual(np.trace(cov), np.trace(S), places=14)

    def test_full_rank_with_more_assets(self):
        cov, _ = ledoit_wolf_cov(factor_returns(40, 60))
        self.assertEqual(np.linalg.matrix_rank(cov), 60)


class TestOptimizers(unittest.TestCase):
    def check_simplex(self, w):
        self.assertTrue(np.all((w == 0.0) | (w > 1e-8)))      # no residues of the solver
        self.assertAlmostEqual(w.sum(), 1.0, places=12)

    def test_min_variance_optimal(self):
        for T, P in ((120, 30), (40, 60)):                     # more sessions, more assets
            cov, _ = ledoit_wolf_cov(factor_returns(T, P, seed=P))
            w, status = min_variance_weights(cov)
            self.assertEqual(status, "qp")
            self.check_simplex(w)
            spread, violation = kkt_gap(cov, np.zeros(P), 1.0, w)
            self.assertLess(spread, 1e-5)
            self.assertLess(violation, 1e-5)
            for v in np.random.default_rng(1).dirichlet(np.ones(P), 200):
                self.assertLessEqual(w @ cov @ w, v @ cov @ v * (1 + 1e-6))

    def test_mean_variance_optimal_and_limits(self):
        r = factor_returns(120, 30, seed=3)
        cov, mean = ledoit_wolf_cov(r)[0], r.mean(axis=0)
        for lam in config.VALIDATION_RISK_AVERSIONS:
            w, status = mean_variance_weights(cov, mean, lam)
            self.assertEqual(status, "qp")
            self.check_simplex(w)
            spread, violation = kkt_gap(cov, mean, lam, w)
            self.assertLess(spread, 1e-5)
            self.assertLess(violation, 1e-5)
        # λ → 0: everything in the asset with the highest mean; λ → ∞: minimum variance
        w0, _ = mean_variance_weights(cov, mean, 1e-6)
        self.assertEqual(int(np.argmax(w0)), int(np.argmax(mean)))
        self.assertGreater(w0.max(), 0.99)
        np.testing.assert_allclose(mean_variance_weights(cov, mean, 1e6)[0], min_variance_weights(cov)[0],
                                   atol=1e-3)

    def test_max_sharpe(self):
        r = factor_returns(120, 30, seed=4)
        cov, mean = ledoit_wolf_cov(r)[0], r.mean(axis=0)
        w_mv, _ = min_variance_weights(cov)
        w, status = max_sharpe_weights(cov, mean, w_mv)
        self.assertEqual(status, "qp")
        self.check_simplex(w)
        sharpe = lambda v: (v @ mean) / np.sqrt(v @ cov @ v)
        # the tangency portfolio is on the frontier: no mean-variance portfolio and no
        # random portfolio has a higher Sharpe ratio
        frontier = [mean_variance_weights(cov, mean, lam)[0] for lam in np.logspace(-1, 4, 30)]
        others = [w_mv, np.full(30, 1 / 30), *frontier, *np.random.default_rng(2).dirichlet(np.ones(30), 200)]
        self.assertGreaterEqual(sharpe(w), max(map(sharpe, others)) - 1e-9)

    def test_max_sharpe_degenerate(self):
        r = factor_returns(120, 30, seed=5)
        cov, mean = ledoit_wolf_cov(r)[0], -np.abs(r.mean(axis=0))
        w_mv = np.full(30, 1 / 30)
        w, status = max_sharpe_weights(cov, mean, w_mv)
        self.assertEqual(status, "degenerate")
        np.testing.assert_array_equal(w, w_mv)


class TestHigh52(unittest.TestCase):
    def test_drawdown_matches_feature(self):
        window = np.random.default_rng(6).normal(0.0, 0.02, (config.WINDOW, 25))
        feature = compute_features(window[None])[0, :, 10]     # drawdown, column 10
        np.testing.assert_allclose(drawdown(window), feature, atol=1e-12)

    def test_top_k_ties(self):
        score = np.array([0.0, -0.1, 0.0, -0.3, 0.0, -0.2])
        np.testing.assert_allclose(top_k_ties(score, 2), [1 / 3, 0, 1 / 3, 0, 1 / 3, 0])
        np.testing.assert_allclose(top_k_ties(score, 4), [0.25, 0.25, 0.25, 0, 0.25, 0])

    def test_closest_to_the_high(self):
        simple = factor_returns(config.WINDOW, 50, seed=9)
        for n_high in (10, 25):                                 # fewer and more than 20 at the high
            s = simple.copy()
            s[-5:, :n_high] = np.abs(s[-5:, :n_high]) + 0.2
            log = np.log1p(s)
            dd = drawdown(log)
            self.assertTrue(np.all(dd[:n_high] == 0.0))
            w = benchmark_weights(log, s)[0]["high52"]
            n = max(int((dd == 0.0).sum()), 20)                # every asset at the high, at least 20
            np.testing.assert_array_equal(np.flatnonzero(w), np.sort(np.argsort(-dd, kind="stable")[:n]))
            np.testing.assert_allclose(w[w > 0], 1 / n)


class TestBacktest(unittest.TestCase):
    def test_every_benchmark(self):
        days, assets = config.WINDOW + 60, 40
        simple = factor_returns(days, assets, seed=8)
        simple[:30, 0] = np.nan                     # listed later
        simple[days - 30:, 1] = np.nan              # delisted during the test
        member = np.ones((days, assets), dtype=bool)
        member[:, 2] = False                        # never in the index
        log = np.log1p(simple)
        split = Split(market="synthetic", log=log, simple=simple, eligible=eligibility_matrix(log, member),
                      dates=pd.bdate_range("2001-01-02", periods=days),
                      assets=pd.Index([f"A{i}" for i in range(assets)]))
        results, statuses, universe, shrinkages = benchmark_backtest(split)
        self.assertEqual(tuple(results), BENCHMARKS)
        self.assertEqual(len(universe), 3)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in shrinkages))
        for res in results.values():
            self.assertEqual(len(res["daily"]), 60)
            self.assertTrue(np.all(np.isfinite(res["daily"])))
            for _, held, w in res["holdings"]:
                self.assertNotIn(2, held)
                self.assertAlmostEqual(w.sum(), 1.0, places=10)
        for s in statuses.values():
            self.assertEqual(sum(s.values()), 3)


if __name__ == "__main__":
    unittest.main()
