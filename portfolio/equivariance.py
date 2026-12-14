"""
Permutation-equivariance error of a portfolio network, for the architecture ablation of
Experiment 1: how close a network that is not equivariant by construction (mlp) gets to
an equivariant behaviour during training.

For a group x of N assets and a permutation P of its assets, an equivariant network gives
the permuted group the permuted portfolio, f(Px) = P f(x). The error is the empirical
equivariance deviation of Kvinge et al. (2022) with the Euclidean distance (their eq. 4),
normalized as their latent-space version (their eq. 6) by the mean distance between the
outputs of two distinct inputs:

    E = mean ‖f(Px) − P f(x)‖₂ / mean_{x ≠ x'} ‖f(x) − f(x')‖₂,

the numerator over a fixed set of probe groups and PROBE_PERMUTATIONS random permutations
of each, the denominator over every pair of distinct probe groups. E measures how much the
portfolio changes when the assets of a group are shuffled, relative to how much it changes
from one group to another: E = 0 for an equivariant network (deep_sets), and E = 1 when
shuffling a group changes its portfolio as much as replacing the group by another.
"""
import numpy as np
import pandas as pd
import torch

from . import config
from .models import build_model
from .sampling import GroupSampler

PROBE_GROUPS = 2_048          # probe groups of each period
PROBE_PERMUTATIONS = 32       # random permutations of each probe group
PROBE_SEED = 104_729          # generator of the probes, independent of the run seed
PERIODS = ("train", "test")   # probe periods: the training period and the test year of a block


def draw_probe(split, block_id, period, scale, n_groups=PROBE_GROUPS, n_perms=PROBE_PERMUTATIONS):
    """
    Probe of one period of a block: `n_groups` groups of `split` drawn like the training
    samples (GroupSampler), standardized with the scale of the block, and `n_perms`
    random permutations of each. The generator depends only on the block and the period,
    so every seed, λ and epoch of a block is measured on the same groups and permutations.

    Returns the features x (M, N, F), float32, and the permutations perms (M, K, N).
    """
    rng = np.random.default_rng([PROBE_SEED, block_id, PERIODS.index(period)])
    sampler = GroupSampler([split], rng)
    x = scale.apply(sampler.features(*sampler.draw(n_groups)))
    perms = np.argsort(rng.random((n_groups, n_perms, config.GROUP_SIZE)), axis=2)
    return torch.from_numpy(x), torch.from_numpy(perms)


@torch.no_grad()
def equivariance_error(model, x, perms):
    """
    Equivariance error of `model` on a probe (draw_probe). A permutation p moves asset
    p[i] to position i: (Px)_i = x_{p[i]} and (P f(x))_i = f(x)_{p[i]}.

    Returns (E, perm_distance, group_distance): perm_distance is the mean over groups and
    permutations of ‖f(Px) − P f(x)‖₂, group_distance the mean over pairs of distinct
    groups of ‖f(x) − f(x')‖₂, and E their ratio.
    """
    model.eval()
    weights = model(x)
    n_groups, n_perms, _ = perms.shape
    rows = torch.arange(n_groups)[:, None]
    perm_distance = 0.0
    for k in range(n_perms):
        p = perms[:, k]
        perm_distance += (model(x[rows, p]) - weights[rows, p]).norm(dim=1).mean().item()
    perm_distance /= n_perms
    pairs = torch.cdist(weights, weights, compute_mode="donot_use_mm_for_euclid_dist")
    group_distance = pairs.sum().item() / (n_groups * (n_groups - 1))     # the diagonal is 0
    error = perm_distance / group_distance if group_distance > 0 else float("nan")
    return error, perm_distance, group_distance


def equivariance_curve(arch, snapshots, risk_aversions, probes, probe_epochs, steps_per_epoch):
    """
    Equivariance error of the model of every λ at every probe epoch, on every probe.
    `snapshots[epoch][k]` is the state_dict of the model of risk_aversions[k] at that epoch
    (epoch 0: the initial weights) and `probes` is {period: draw_probe(...)}. One row per
    (epoch, λ, period).
    """
    model = build_model(arch)
    rows = []
    for epoch in probe_epochs:
        for k, lam in enumerate(risk_aversions):
            model.load_state_dict(snapshots[epoch][k])
            for period, (x, perms) in probes.items():
                error, perm_distance, group_distance = equivariance_error(model, x, perms)
                rows.append({"epoch": epoch, "steps": epoch * steps_per_epoch, "risk_aversion": lam,
                             "period": period, "error": error, "perm_distance": perm_distance,
                             "group_distance": group_distance})
    return pd.DataFrame(rows)
