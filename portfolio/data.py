"""
Market panels, investable universe and walk-forward splits.

Each market lives in data_dir/<market>/, as written by the data pipeline
(data_pipeline/clean.py) or by any other source in the same format:

    returns.csv      daily total returns (fraction), one row per session (first column
                     "Date") and one column per asset; NaN outside the life of the asset
                     and during suspensions.
    membership.csv   index membership: one row of 0/1 per effective date of a change,
                     valid until the next row; an asset missing from the file is never a
                     member. A fixed universe (the biased one) has a single row.
    panel_info.json  (in data_dir, optional) description of the panels, with their universe.

Eligibility: an asset is eligible for the portfolio formed at t if it was an index
member at the close of t-1 and has a complete feature window [t-WINDOW, t). Membership at
t-1 is used because the data do not carry the announcement dates of index changes.
Nothing is required of the holding period [t, t+HORIZON): requiring it would exclude the
assets that are delisted while held. The same rule is used in training, in the
evaluation and in the benchmarks, in both universes.

During a holding period a missing return counts as 0 (`holding_returns`): a delisted or
suspended asset stays in cash at its last price until the next rebalance. There is no
liquidity filter: index membership is the filter.

Markets never mix: each one keeps its own trading calendar and currency, and every
sample is drawn from a single market.
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

RETURNS_FILE = "returns.csv"
MEMBERSHIP_FILE = "membership.csv"


@dataclass
class Market:
    """Full panel of one market, in its own trading calendar."""
    name: str
    simple: pd.DataFrame     # daily simple returns, NaN where there is no data
    log: pd.DataFrame        # log1p(simple), same NaN pattern
    member: pd.DataFrame     # bool, index member at the close of the previous session


@dataclass
class Split:
    """A contiguous range of sessions of one market, as arrays (days × assets)."""
    market: str
    log: np.ndarray
    simple: np.ndarray
    eligible: np.ndarray
    dates: pd.DatetimeIndex
    assets: pd.Index

    @property
    def mean_universe(self):
        """Mean number of eligible assets per session (sessions with a full window)."""
        return float(self.eligible[config.WINDOW:].sum(axis=1).mean())


def list_markets(data_dir):
    """Markets with a <market>/returns.csv panel in data_dir, in the order of config.MARKET_ORDER."""
    found = [m for m in os.listdir(data_dir) if os.path.exists(os.path.join(data_dir, m, RETURNS_FILE))]
    known = [m for m in config.MARKET_ORDER if m in found]
    return known + sorted(set(found) - set(known))


def panel_universe(data_dir):
    """Universe of the panels of data_dir, from its panel_info.json (None if there is none)."""
    path = os.path.join(data_dir, "panel_info.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("universe")


def resolve_markets(spec, available):
    """
    Market selection from the command line: 'all' or a comma-separated list. Returns the
    selected markets in the order of `available`.
    """
    spec = (spec or "").strip()
    if spec.lower() == "all":
        return list(available)
    requested = [s.strip() for s in spec.replace(",", " ").split() if s.strip()]
    if not requested:
        raise ValueError("Empty market selection (expected 'all' or a list of markets).")
    unknown = [m for m in requested if m not in available]
    if unknown:
        raise ValueError(f"Unknown markets {unknown}. Available: {list(available)} or 'all'.")
    return [m for m in available if m in requested]


def load_market(data_dir, name):
    """Loads the return panel and the daily membership of one market."""
    simple = pd.read_csv(os.path.join(data_dir, name, RETURNS_FILE), index_col=0, parse_dates=True)
    member = load_membership(os.path.join(data_dir, name, MEMBERSHIP_FILE), simple.index, simple.columns)
    return Market(name=name, simple=simple, log=np.log1p(simple), member=member)


def load_membership(path, index, columns):
    """
    member[t, i] is True if asset i was in the index at the close of t-1, the previous
    session of the panel calendar.

    The membership file has one row per effective date of a change, valid from that date
    until the next one. It is carried to the panel calendar forward (a change on a day
    without a session applies from the next session) and shifted by one session. An asset
    missing from the file is never a member.
    """
    changes = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    changes = changes.reindex(columns=columns).fillna(0)
    daily = changes.reindex(index, method="ffill").fillna(0)
    return daily.shift(1).fillna(0).astype(bool)


def walk_forward_anchor(data_dir):
    """
    First session of the reference market (config.REFERENCE_MARKET, or the first market of
    data_dir if it has no such market). Every market uses the same anchor, so block b
    tests the same calendar year in all of them.
    """
    markets = list_markets(data_dir)
    if not markets:
        raise FileNotFoundError(f"No <market>/{RETURNS_FILE} panel in {data_dir}.")
    ref = config.REFERENCE_MARKET if config.REFERENCE_MARKET in markets else markets[0]
    return pd.read_csv(os.path.join(data_dir, ref, RETURNS_FILE), index_col=0, parse_dates=True, nrows=1).index[0]


def split_positions(index, block_id, anchor):
    """
    Walk-forward positions in `index`: (train start, test start, test end).

    The test of block b is the calendar year anchor.year + FIRST_TEST_OFFSET + b, from 1
    January to 31 December; training uses every session from the anchor to the previous
    31 December (expanding window).
    """
    year = anchor.year + config.FIRST_TEST_OFFSET + block_id
    start = index.searchsorted(anchor)
    test0 = index.searchsorted(pd.Timestamp(year, 1, 1))
    test1 = index.searchsorted(pd.Timestamp(year + 1, 1, 1))
    if test0 - config.WINDOW < start:
        raise ValueError(f"Block {block_id}: fewer than {config.WINDOW} sessions before the test.")
    return start, test0, test1


def eligibility_matrix(log, member, window=config.WINDOW):
    """
    Point-in-time universe of a range of sessions: elig[t, i] is True if asset i was an
    index member at the close of t-1 and has no missing return in [t-window, t). Rows
    t < window are False.
    """
    days = log.shape[0]
    valid = np.zeros((days + 1, log.shape[1]), dtype=np.int64)
    np.cumsum(~np.isnan(log), axis=0, out=valid[1:])       # valid[b] - valid[a]: data in [a, b)
    elig = np.zeros(log.shape, dtype=bool)
    if days > window:
        elig[window:] = (valid[window:days] - valid[:days - window]) == window
    return elig & np.asarray(member, dtype=bool)


def make_split(market, rows):
    """Split of `market` over the positions `rows` (a slice), with its eligibility."""
    log = market.log.values[rows]
    return Split(market=market.name, log=log, simple=market.simple.values[rows],
                 eligible=eligibility_matrix(log, market.member.values[rows]),
                 dates=market.simple.index[rows], assets=market.simple.columns)


def walk_forward_split(market, block_id, anchor):
    """
    (train, test) splits of a market for one block. The test split carries the WINDOW
    sessions before the test year, so that features exist from its first day.
    """
    start, test0, test1 = split_positions(market.simple.index, block_id, anchor)
    return (make_split(market, slice(start, test0)),
            make_split(market, slice(test0 - config.WINDOW, test1)))


def holding_returns(simple):
    """Returns of a holding period with NaN -> 0 (delisted or suspended: cash at the last price)."""
    return np.nan_to_num(simple, nan=0.0)


def gather_windows(matrix, ts, idx, n_steps, offset):
    """(B, n_steps, N): `n_steps` rows from t + offset of the assets idx of each sample."""
    rows = ts[:, None] + np.arange(offset, offset + n_steps)[None, :]
    return matrix[rows[:, :, None], idx[:, None, :]]
