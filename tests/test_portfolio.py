"""
Checks of the method on synthetic data (no market data needed):

    python -m unittest discover tests
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from portfolio import config
from portfolio.backtest import buy_and_hold_period, ensemble_backtest
from portfolio.data import MEMBERSHIP_FILE, RETURNS_FILE, Split, eligibility_matrix, list_markets, load_market
from portfolio.equivariance import draw_probe, equivariance_error
from portfolio.features import FeatureScale, compute_features
from portfolio.models import ARCHITECTURES, build_model, is_equivariant, n_parameters
from portfolio.sampling import GroupSampler, estimate_scale
from portfolio.training import buy_and_hold_returns, holding_growth, mean_variance_utility, train


def reference_features(window):
    """compute_features for one group (T, N), written asset by asset."""
    T, N = window.shape
    ew = window.mean(axis=1)
    corr = np.corrcoef(window.T)
    out = []
    for i in range(N):
        r = window[:, i]
        p = np.cumsum(r)
        top, bottom = max(p.max(), 0.0), min(p.min(), 0.0)
        c63 = r[-63:] - r[-63:].mean()
        sd63 = r[-63:].std(ddof=1) + 1e-8
        beta = np.mean((r - r.mean()) * (ew - ew.mean())) / (np.mean((ew - ew.mean()) ** 2) + 1e-8)
        resid = (r - r.mean()) - beta * (ew - ew.mean())
        out.append([r[-1], r[-5:].sum(), r[-21:].sum(), r[-63:-21].sum(), r[:-21].sum(),
                    r[-21:].std(ddof=1), r[-63:].std(ddof=1), r.std(ddof=1),
                    np.mean(c63 ** 3) / sd63 ** 3, np.mean(c63 ** 4) / sd63 ** 4 - 3.0,
                    p[-1] - top, (p[-1] - bottom) / (top - bottom + 1e-8),
                    (corr[i].sum() - 1.0) / (N - 1), beta, resid.std(ddof=1)])
    return np.array(out)


def synthetic_split(days=420, assets=40, seed=0):
    """A market with random returns, a few missing values and changing membership."""
    rng = np.random.default_rng(seed)
    simple = rng.normal(0.0004, 0.02, (days, assets))
    simple[:30, 0] = np.nan                     # listed later
    simple[300:, 1] = np.nan                    # delisted
    member = np.ones((days, assets), dtype=bool)
    member[:, 2] = False                        # never in the index
    log = np.log1p(simple)
    return Split(market="synthetic", log=log, simple=simple, eligible=eligibility_matrix(log, member),
                 dates=pd.bdate_range("2001-01-02", periods=days), assets=pd.Index([f"A{i}" for i in range(assets)]))


class TestFeatures(unittest.TestCase):
    def test_matches_reference(self):
        windows = np.random.default_rng(1).normal(0.0, 0.02, (5, config.WINDOW, config.GROUP_SIZE))
        fast = compute_features(windows)
        for b in range(len(windows)):
            np.testing.assert_allclose(fast[b], reference_features(windows[b]), rtol=1e-8, atol=1e-12)

    def test_scale_standardizes(self):
        raw = np.random.default_rng(2).normal(3.0, 5.0, (200, config.GROUP_SIZE, config.N_FEATURES))
        z = FeatureScale.fit([raw[:100], raw[100:]]).apply(raw).reshape(-1, config.N_FEATURES)
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-5)


class TestUniverse(unittest.TestCase):
    def test_eligibility(self):
        split = synthetic_split()
        W = config.WINDOW
        self.assertFalse(split.eligible[:W].any())
        self.assertFalse(split.eligible[:, 2].any())                        # not a member
        self.assertFalse(split.eligible[W + 29, 0])                         # window not complete
        self.assertTrue(split.eligible[W + 30, 0])
        self.assertTrue(split.eligible[300, 1])                             # quoted until t-1
        self.assertFalse(split.eligible[301, 1])                            # no data at t-1

    def test_fixed_universe(self):
        """A membership file with a single row (biased universe): a fixed set of assets."""
        dates = pd.bdate_range("2001-01-02", periods=300)
        ret = pd.DataFrame(np.random.default_rng(3).normal(0.0, 0.02, (300, 3)), index=dates,
                           columns=["A", "B", "C"])
        members = pd.DataFrame({"A": [1], "B": [1]}, index=pd.DatetimeIndex(["2001-01-01"], name="Date"))
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "m"))
            ret.to_csv(os.path.join(d, "m", RETURNS_FILE))
            members.to_csv(os.path.join(d, "m", MEMBERSHIP_FILE))
            market = load_market(d, "m")
        self.assertTrue(market.member[["A", "B"]].iloc[1:].all().all())
        self.assertFalse(market.member["C"].any())                          # not in the file
        eligible = eligibility_matrix(market.log.values, market.member.values)
        self.assertTrue(eligible[config.WINDOW:, :2].all())
        self.assertFalse(eligible[:config.WINDOW].any() or eligible[:, 2].any())

    def test_market_order(self):
        """Known markets in the order of config.MARKET_ORDER, then the others alphabetically."""
        with tempfile.TemporaryDirectory() as d:
            for m in ("zeta", "japan", "alpha", "us", "canada"):
                os.makedirs(os.path.join(d, m))
                open(os.path.join(d, m, RETURNS_FILE), "w").close()
            os.makedirs(os.path.join(d, "no_panel"))
            self.assertEqual(list_markets(d), ["canada", "us", "japan", "alpha", "zeta"])


class TestObjective(unittest.TestCase):
    def test_training_returns_match_backtest(self):
        rng = np.random.default_rng(3)
        future = rng.normal(0.0005, 0.03, (4, config.HORIZON, config.GROUP_SIZE))
        weights = rng.dirichlet(np.ones(config.GROUP_SIZE), 4)
        daily = buy_and_hold_returns(torch.from_numpy(weights), holding_growth(torch.from_numpy(future))).numpy()
        for b in range(4):
            np.testing.assert_allclose(daily[b], buy_and_hold_period(future[b], weights[b])[0], atol=1e-14)

    def test_variance_only(self):
        daily = torch.randn(3, config.HORIZON)
        np.testing.assert_allclose(mean_variance_utility(daily, float("inf")).numpy(),
                                   -daily.var(dim=1, correction=1).numpy())


class TestModels(unittest.TestCase):
    def test_parameters_and_equivariance(self):
        expected = {"deep_sets": 2113, "mlp": 20564}
        x = torch.randn(3, config.GROUP_SIZE, config.N_FEATURES)
        perm = torch.randperm(config.GROUP_SIZE)
        for arch in ARCHITECTURES:
            model = build_model(arch)
            self.assertEqual(n_parameters(model), expected[arch])
            w = model(x)
            torch.testing.assert_close(w.sum(dim=1), torch.ones(3))
            if is_equivariant(arch):
                torch.testing.assert_close(model(x[:, perm]), w[:, perm])


class TestTrainingAndBacktest(unittest.TestCase):
    def test_joint_training_reproduces_single(self):
        split = synthetic_split()
        scale = estimate_scale([split], block_id=0, n_groups=500)

        def run(lams):
            torch.manual_seed(7)
            first = build_model("deep_sets")
            models = [first] + [build_model("deep_sets") for _ in lams[1:]]
            for m in models[1:]:
                m.load_state_dict(first.state_dict())
            sampler = GroupSampler([split], np.random.default_rng(7))
            return train(models, lams, sampler, scale, [1], log=lambda _: None)[0][1]

        joint, single = run([0.0, 10.0]), run([10.0])
        for name, value in single[0].items():
            torch.testing.assert_close(joint[1][name], value, rtol=0, atol=0)

    def test_ensemble_backtest(self):
        split = synthetic_split()
        scale = estimate_scale([split], block_id=0, n_groups=500)
        torch.manual_seed(0)
        model, other = build_model("deep_sets"), build_model("deep_sets")
        together = ensemble_backtest([model, other], scale, split, seed=5, eval_samples=300)
        alone = ensemble_backtest([model], scale, split, seed=5, eval_samples=300)[0]
        # Every model sees the same groups: a model gets the same portfolio with or without others
        np.testing.assert_array_equal(together[0]["daily"], alone["daily"])
        for (t0, held_a, w_a), (t1, held_b, w_b) in zip(together[0]["holdings"], alone["holdings"]):
            self.assertEqual(t0, t1)
            np.testing.assert_array_equal(held_a, held_b)
            np.testing.assert_array_equal(w_a, w_b)
            self.assertLessEqual(len(held_a), config.PORTFOLIO_SIZE)
            self.assertAlmostEqual(w_a.sum(), 1.0, places=12)
        self.assertAlmostEqual(alone["turnovers"][0], 1.0)                # the year starts in cash
        self.assertEqual(len(alone["daily"]), split.log.shape[0] - config.WINDOW)


class TestEquivariance(unittest.TestCase):
    def setUp(self):
        self.split = synthetic_split()
        self.scale = estimate_scale([self.split], block_id=0, n_groups=500)

    def test_probe_depends_only_on_block_and_period(self):
        x, perms = draw_probe(self.split, 0, "train", self.scale, n_groups=32, n_perms=4)
        again, perms_again = draw_probe(self.split, 0, "train", self.scale, n_groups=32, n_perms=4)
        other, _ = draw_probe(self.split, 1, "train", self.scale, n_groups=32, n_perms=4)
        self.assertEqual(tuple(x.shape), (32, config.GROUP_SIZE, config.N_FEATURES))
        self.assertTrue(torch.equal(x, again) and torch.equal(perms, perms_again))
        self.assertFalse(torch.equal(x, other))
        np.testing.assert_array_equal(np.sort(perms.numpy(), axis=2),
                                      np.broadcast_to(np.arange(config.GROUP_SIZE), perms.shape))

    def test_error_of_each_architecture(self):
        x, perms = draw_probe(self.split, 0, "test", self.scale, n_groups=64, n_perms=8)
        torch.manual_seed(0)
        for arch in ARCHITECTURES:
            error, _, group_distance = equivariance_error(build_model(arch), x, perms)
            self.assertGreater(group_distance, 0.0)
            if is_equivariant(arch):
                self.assertLess(error, 1e-4)
            else:
                self.assertGreater(error, 0.1)

    def test_error_of_a_rule_by_position(self):
        # Scores of the first feature plus a bias by position:
        # E = mean ‖f(Px) − P f(x)‖₂ / mean_{i ≠ j} ‖f(x_i) − f(x_j)‖₂
        bias = torch.linspace(-1.0, 1.0, config.GROUP_SIZE)

        class ByPosition(torch.nn.Module):
            def forward(self, x):
                return torch.softmax(x[..., 0] + bias, dim=1)

        n_groups, n_perms = 16, 8
        x, perms = draw_probe(self.split, 0, "train", self.scale, n_groups=n_groups, n_perms=n_perms)
        f = ByPosition()
        error, _, _ = equivariance_error(f, x, perms)
        w, rows = f(x), torch.arange(n_groups)[:, None]
        shuffled = torch.stack([(f(x[rows, perms[:, k]]) - w[rows, perms[:, k]]).norm(dim=1)
                                for k in range(n_perms)])
        between = torch.stack([(w[i] - w[j]).norm() for i in range(n_groups) for j in range(n_groups) if i != j])
        self.assertAlmostEqual(error, (shuffled.mean() / between.mean()).item(), places=5)

    def test_error_of_a_rule_that_ignores_the_assets(self):
        # The same portfolio for every group: no distance between groups, E undefined
        w = torch.softmax(torch.linspace(-1.0, 1.0, config.GROUP_SIZE), dim=0)

        class Fixed(torch.nn.Module):
            def forward(self, x):
                return w.expand(x.shape[0], -1)

        x, perms = draw_probe(self.split, 0, "train", self.scale, n_groups=16, n_perms=8)
        error, perm_distance, group_distance = equivariance_error(Fixed(), x, perms)
        self.assertGreater(perm_distance, 0.0)
        self.assertEqual(group_distance, 0.0)
        self.assertTrue(np.isnan(error))

    def test_extra_checkpoints_leave_the_models_unchanged(self):
        def run(checkpoints):
            torch.manual_seed(7)
            model = build_model("mlp")
            sampler = GroupSampler([self.split], np.random.default_rng(7))
            return train([model], [10.0], sampler, self.scale, checkpoints, log=lambda _: None)[0][2][0]

        with_probes, alone = run([1, 2]), run([2])
        for name, value in alone.items():
            torch.testing.assert_close(with_probes[name], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
