"""
Random groups of assets: the training samples and the sample of the feature scale.
"""
import numpy as np

from . import config
from .data import gather_windows, holding_returns
from .features import FeatureScale, compute_features


class GroupSampler:
    """
    Draws groups from the training splits of one or several markets. Each sample is

      * a market, with probability proportional to its mean number of eligible assets
        per session in the split (markets never mix within a sample);
      * a session t, uniform among those with a full holding period inside the split and
        at least GROUP_SIZE eligible assets;
      * GROUP_SIZE assets eligible at t, at random without replacement and in random order.
    """

    def __init__(self, splits, rng):
        self.splits = list(splits)
        sizes = np.array([s.mean_universe for s in self.splits])
        self.probs = sizes / sizes.sum()
        self.rng = rng
        self.sessions = []
        for s in self.splits:
            t = np.arange(config.WINDOW, s.log.shape[0] - config.HORIZON + 1)
            t = t[s.eligible[t].sum(axis=1) >= config.GROUP_SIZE]
            if len(t) == 0:
                raise RuntimeError(f"{s.market}: no session with {config.GROUP_SIZE} eligible assets.")
            self.sessions.append(t)

    def draw(self, n):
        """n samples: market index (n,), session (n,) and assets (n, GROUP_SIZE)."""
        markets = self.rng.choice(len(self.splits), size=n, p=self.probs)
        ts = np.empty(n, dtype=np.int64)
        idx = np.empty((n, config.GROUP_SIZE), dtype=np.int64)
        for i, m in enumerate(markets):
            days = self.sessions[m]
            ts[i] = days[self.rng.integers(len(days))]
            candidates = np.flatnonzero(self.splits[m].eligible[ts[i]])
            idx[i] = self.rng.choice(candidates, config.GROUP_SIZE, replace=False)
        return markets, ts, idx

    def features(self, markets, ts, idx):
        """Raw features (n, GROUP_SIZE, F) of drawn samples."""
        out = np.empty((len(ts), config.GROUP_SIZE, config.N_FEATURES))
        for m in np.unique(markets):
            sel = markets == m
            windows = gather_windows(self.splits[m].log, ts[sel], idx[sel], config.WINDOW, -config.WINDOW)
            out[sel] = compute_features(windows)
        return out

    def returns(self, markets, ts, idx):
        """Holding-period returns (n, HORIZON, GROUP_SIZE) of drawn samples, NaN -> 0."""
        out = np.empty((len(ts), config.HORIZON, config.GROUP_SIZE))
        for m in np.unique(markets):
            sel = markets == m
            out[sel] = holding_returns(
                gather_windows(self.splits[m].simple, ts[sel], idx[sel], config.HORIZON, 0))
        return out

    def sample(self, n):
        """Raw features and holding-period returns of n new samples."""
        drawn = self.draw(n)
        return self.features(*drawn), self.returns(*drawn)


def estimate_scale(train_splits, block_id, n_groups=config.SCALE_GROUPS, chunk=2_048):
    """
    FeatureScale of a block: features of `n_groups` groups drawn like the training
    samples from `train_splits`, with a generator that depends only on the block (every
    seed and λ of the block shares the scale, and the training draws are not affected).
    """
    sampler = GroupSampler(train_splits, np.random.default_rng([config.SCALE_SEED, block_id]))
    sizes = [min(chunk, n_groups - s) for s in range(0, n_groups, chunk)]
    return FeatureScale.fit(sampler.features(*sampler.draw(n)) for n in sizes)
