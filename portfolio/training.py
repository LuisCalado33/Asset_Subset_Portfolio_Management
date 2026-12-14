"""
Training objective and loop.

Each sample is a group of assets at a session t (`GroupSampler`). The network outputs
the weights of the group, the portfolio is bought at t and held without trading for the
HORIZON sessions of the holding period, so its weights drift with prices, as in the
evaluation. The objective is the mean-variance utility of its daily returns,

    U = mean_h(r_h) − λ · var_h(r_h),

averaged over the batch; the loss is −U. λ = inf minimizes the variance alone.
Transaction costs are not part of the objective: samples are independent, with no
previous portfolio.
"""
import copy
import math
import time

import numpy as np
import pandas as pd
import torch

from . import config


def holding_growth(future):
    """Cumulative growth Π_{s≤h} (1 + r_s) of each asset over the holding period, (B, H, N)."""
    return torch.cumprod(1.0 + future, dim=1)


def buy_and_hold_returns(weights, growth):
    """
    Daily returns (B, H) of a portfolio bought with `weights` (B, N) at the start of the
    holding period and not traded afterwards. With V_h = Σ_i w_i Π_{s≤h} (1 + r_{i,s})
    and V_0 = 1, the return of day h is V_h / V_{h-1} − 1. `growth` is holding_growth of
    the holding-period returns.
    """
    value = torch.bmm(growth, weights.unsqueeze(-1)).squeeze(-1)             # (B, H)
    previous = torch.cat([torch.ones_like(value[:, :1]), value[:, :-1]], dim=1)
    return value / previous - 1.0


def mean_variance_utility(daily, risk_aversion):
    """Per sample, mean − λ·variance (ddof 1) of the daily returns (B, H); λ = inf: −variance."""
    variance = daily.var(dim=1, correction=1)
    if math.isinf(risk_aversion):
        return -variance
    return daily.mean(dim=1) - risk_aversion * variance


def train(models, risk_aversions, sampler, scale, checkpoints, log=print):
    """
    Trains `models` together, model k with risk aversion risk_aversions[k]: every model
    sees exactly the same batches, so their comparison is paired. An epoch is
    SAMPLES_PER_EPOCH samples in batches of BATCH_SIZE, with Adam at LEARNING_RATE.
    Training runs for max(checkpoints) epochs.

    Returns (snapshots, history): snapshots[epoch] is the list of state_dicts of the
    models at the end of that epoch, for every epoch in `checkpoints`; history has, per
    epoch and model, the mean over its batches of the utility, the mean daily return and
    the variance of the daily returns.
    """
    optimizers = [torch.optim.Adam(m.parameters(), lr=config.LEARNING_RATE) for m in models]
    steps_per_epoch = config.SAMPLES_PER_EPOCH // config.BATCH_SIZE
    last_epoch = max(checkpoints)
    report_every = max(1, last_epoch // 10)
    snapshots, history = {}, []
    start = time.time()

    for epoch in range(1, last_epoch + 1):
        for m in models:
            m.train()
        sums = np.zeros((len(models), 3))
        for _ in range(steps_per_epoch):
            raw, future = sampler.sample(config.BATCH_SIZE)
            x = torch.from_numpy(scale.apply(raw))
            growth = holding_growth(torch.from_numpy(future.astype(np.float32)))
            for k, (model, opt) in enumerate(zip(models, optimizers)):
                opt.zero_grad()
                daily = buy_and_hold_returns(model(x), growth)
                utility = mean_variance_utility(daily, risk_aversions[k])
                loss = -utility.mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    sums[k] += (utility.mean().item(), daily.mean().item(),
                                daily.var(dim=1, correction=1).mean().item())

        for k, lam in enumerate(risk_aversions):
            u, r, v = sums[k] / steps_per_epoch
            history.append({"epoch": epoch, "risk_aversion": lam, "utility": u,
                            "mean_return": r, "variance": v})
        if epoch in checkpoints:
            snapshots[epoch] = [copy.deepcopy(m.state_dict()) for m in models]
        if epoch % report_every == 0 or epoch == last_epoch:
            vols = " ".join(f"lambda={lam:g}: {math.sqrt(252 * sums[k, 2] / steps_per_epoch):.3f}"
                            for k, lam in enumerate(risk_aversions))
            log(f"  epoch {epoch:>5}/{last_epoch} | {(time.time() - start) / 60:5.1f} min | "
                f"annualized in-sample volatility: {vols}")
    return snapshots, pd.DataFrame(history)
