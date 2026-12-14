"""
Cleaning of the raw daily total returns, the same for both universes. The steps, in this
order (`clean_returns` chains them):

  0) Safety net: a return <= -100 % or not finite stops the cleaning with an error.
     Dropping the series would remove precisely a bankrupt company.
  1) Foreign lines out: RICs of US and Johannesburg exchanges inside canada and europe
     (another currency and calendar).
  2) Series of another instrument -> price return, the whole series (JCI.N^I16 carries
     the total return of Tyco).
  3) Corporate actions booked wrongly -> price return: days with |r| >= 30 % that the
     adjusted price does not back.
  4) Days Eikon skips -> price return. TR.TotalReturn omits sessions in which the stock
     traded (bank holidays with the exchange open, holidays of a single exchange in
     Europe) and the next day does not include them. The whole missing sessions are added
     and the gaps of fewer than 10 sessions are filled.
  5) Calendar: out the dates on which fewer than half of the live assets trade; the return
     of those that did trade is compounded with their next observation.
  6) Suspensions -> NaN: 10 or more sessions in a row without trading. The return of the
     resumption is kept: it is the real change during the suspension (NMC.L^D20, -99.99 %
     in 2020).
  7) Short gaps -> 0: local holidays and days without trading; the day of the resumption
     already carries the accumulated move.
  8) Duplicated members: a membership period with the same return as another member on
     almost every day is removed (in the paper, only Ferrovial, CCIT.MC^L09, 2009-2010).
  9) Currency (only the markets with MarketSpec.currency, Europe) -> EUR.

Everything is a rule, without case-by-case fixes. Steps 2, 3 and 4 repair with the price
instead of deleting: deleting would leave a gap that step 7 would set to 0.
"""
import numpy as np
import pandas as pd

from .markets import BASE_CURRENCY, CURRENCY_BY_SUFFIX, MARKETS, exchange_suffix

# Step 2: a series is replaced if its total return barely resembles its own adjusted
# price AND the price moves with the market clearly better than the total return: the
# market decides which of the two series is right. Without the second condition BNY.N
# would fall, whose total return is right and whose price series is broken (correlation
# with the market 0.73 against 0.54). Measured without the days of |r| > 30 %.
SERIES_CORR_MAX = 0.50
SERIES_MARKET_MARGIN = 0.10
SERIES_MIN_OBS = 250

# Step 3: TR.TotalReturn sometimes adds a distribution to a series that already had it: a
# huge total return with the price still (SDE.TO +171 % on 2023-06-21 with the price at
# -2 %). Flagged if |r| >= 30 % and the adjusted price moves less than half of it.
CORP_RET_MIN = 0.30
CORP_PRICE_RATIO = 0.50

# Steps 4 and 5: a date is a session if at least half of the live assets trade. Step 4
# measures it with the price (to add the sessions the total return skips) and step 5 with
# the total return (to remove those on which only a few exchanges open).
DATE_COVERAGE_MIN = 0.50

# Step 6: 10 sessions. In the US the longest run of identical closes in the cells used is
# 4, and no holiday or long weekend chains that many.
SUSPENSION_MIN = 10

# Step 8: a membership period is a copy if on at least 90 % of its days with a non-zero
# return (and at least 20 days) another member has exactly the same return. Share classes
# (GOOG/GOOGL) and dual lines (Unilever) move alike, but not equally: not even 10 %.
DUP_FRACTION = 0.90
DUP_MIN_DAYS = 20


# ── Currency ──────────────────────────────────────────────────────────────────────────

def load_fx(path):
    """Exchange rates of download_fx.py (Date + one column per currency, units of it per euro)."""
    fx = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    fx.index.name = "Date"
    return fx


def currencies(columns, mapping=None):
    """RICs -> Series with the currency of each. Fails on an exchange without a currency."""
    mapping = CURRENCY_BY_SUFFIX if mapping is None else mapping
    cur = pd.Series([mapping.get(exchange_suffix(c)) for c in columns], index=list(columns))
    if cur.isna().any():
        missing = sorted({exchange_suffix(c) for c in cur.index[cur.isna()]})
        raise KeyError(f"Exchanges without a currency: {missing}. Add them to markets.CURRENCY_BY_SUFFIX.")
    return cur


def convert_currency(ret, fx, base=BASE_CURRENCY):
    """
    Returns in local currency -> returns in `base`:

        1 + r_base(t) = (1 + r_local(t)) · fx(t_prev) / fx(t)

    with t_prev the previous day with data of that column, so that the exchange rate covers
    the same span as the return. `fx`: units of each currency per unit of `base`.
    Returns (converted returns, {currency: number of columns}).
    """
    cur = currencies(ret.columns)
    missing = sorted(set(cur) - set(fx.columns) - {base})
    if missing:
        raise KeyError(f"No exchange rates for {missing}: add them with download_fx.py.")
    fx = fx.reindex(ret.index.union(fx.index)).ffill().reindex(ret.index)
    fx[base] = 1.0
    if fx[list(cur.unique())].isna().any().any():
        raise ValueError("The exchange rates do not cover the whole panel.")
    out = ret.copy()
    for currency in sorted(set(cur) - {base}):
        f = fx[currency].to_numpy()
        for c in cur.index[cur == currency]:
            vals = ret[c].to_numpy(copy=True)
            obs = np.flatnonzero(~np.isnan(vals))
            if obs.size == 0:
                continue
            prev = np.empty_like(obs)
            prev[0] = max(obs[0] - 1, 0)
            prev[1:] = obs[:-1]
            vals[obs] = (1.0 + vals[obs]) * f[prev] / f[obs] - 1.0
            out[c] = vals
    return out, cur.value_counts().to_dict()


# ── Steps ─────────────────────────────────────────────────────────────────────────────

def _alive(v):
    """Cells between the first and the last observation of each column."""
    obs = ~np.isnan(v)
    return np.maximum.accumulate(obs, 0) & np.maximum.accumulate(obs[::-1], 0)[::-1]


def price_returns(prices, index):
    """Return of the adjusted price over its own calendar (from its last close), aligned to `index`."""
    return prices.apply(lambda s: s.dropna().pct_change()).reindex(index)


def drop_foreign_lines(ret, market):
    """Step 1. Returns (panel, [dropped RICs])."""
    suffixes = MARKETS[market].foreign_suffixes if market in MARKETS else set()
    out = [c for c in ret.columns if exchange_suffix(c) in suffixes]
    return ret.drop(columns=out), out


def repair_other_instrument(ret, rp, corr_max=SERIES_CORR_MAX, margin=SERIES_MARKET_MARGIN,
                            min_obs=SERIES_MIN_OBS):
    """Step 2. `rp`: price returns aligned to `ret`. Returns (panel, {ric: diagnostics}) of the replaced series."""
    mkt = ret.clip(-0.5, 0.5).median(axis=1)         # robust market: cross-sectional median
    out, info = ret.copy(), {}
    for c in ret.columns:
        if c not in rp:
            continue
        d = pd.DataFrame({"tr": ret[c], "px": rp[c], "m": mkt}).dropna()
        d = d[(d.tr.abs() < CORP_RET_MIN) & (d.px.abs() < CORP_RET_MIN)]
        if len(d) < min_obs:
            continue
        c_tp, c_tm, c_pm = d.tr.corr(d.px), d.tr.corr(d.m), d.px.corr(d.m)
        if c_tp < corr_max and c_pm > c_tm + margin:
            alive = ret[c].notna()
            out[c] = rp[c].where(alive)
            info[c] = {"corr_total_price": round(float(c_tp), 3), "corr_total_market": round(float(c_tm), 3),
                       "corr_price_market": round(float(c_pm), 3), "obs": int(alive.sum())}
    return out, info


def repair_corporate_actions(ret, rp, ret_min=CORP_RET_MIN, price_ratio=CORP_PRICE_RATIO):
    """
    Step 3. Days with |r| >= ret_min that the adjusted price does not back
    (|r_price| < price_ratio·|r|) -> r is replaced by r_price. Without a price nothing
    changes. Returns (panel, DataFrame of the cases).
    """
    rp = rp.reindex(columns=ret.columns)
    m = (ret.abs() >= ret_min) & (rp.abs() < price_ratio * ret.abs()) & rp.notna()
    cases = [(c, d.date(), ret.at[d, c], rp.at[d, c]) for c in ret.columns[m.any()] for d in ret.index[m[c].to_numpy()]]
    return ret.mask(m, rp), pd.DataFrame(cases, columns=["ric", "date", "r_total", "r_price"])


def add_skipped_sessions(ret, prices, coverage_min=DATE_COVERAGE_MIN):
    """
    Step 4a. Sessions the total return skips entirely: weekdays inside the panel on which
    the price has data for at least `coverage_min` of the live assets and the panel lacks
    the date. They are added empty; fill_skipped_days fills them. Returns (panel, [dates]).
    """
    px = prices.reindex(columns=[c for c in ret.columns if c in prices]).sort_index()
    v = px.to_numpy()
    coverage = pd.Series((~np.isnan(v)).sum(1) / np.maximum(_alive(v).sum(1), 1), index=px.index)
    new = px.index.difference(ret.index)
    new = new[(new.dayofweek < 5) & (new > ret.index[0]) & (new < ret.index[-1])]
    new = new[coverage.reindex(new).to_numpy() >= coverage_min]
    return ret.reindex(ret.index.union(new)), [str(d.date()) for d in new]


def fill_skipped_days(ret, prices, max_len=SUSPENSION_MIN):
    """
    Step 4b. Gaps within the life of an asset in which the stock traded and the total
    return of the resumption does not include them. For each gap [a, z) with a price on
    a-1, z-1 and z, the total return of z is compared with the one-day price return
    (z-1 -> z) and with that of the whole gap (a-1 -> z). If it is closer to the one-day
    return, the days of the gap get the price return. Only gaps shorter than `max_len`: in
    a longer one the prices before and after may not be of the same security.
    Returns (panel, number of gaps filled, number of cells).
    """
    v = ret.to_numpy(copy=True)
    levels = prices.reindex(columns=ret.columns).reindex(ret.index)
    p = levels.to_numpy()
    rpn = levels.apply(lambda s: s.dropna().pct_change()).reindex(ret.index).to_numpy()
    gap = np.isnan(v) & _alive(v)
    n_gaps = n_cells = 0
    for j in np.flatnonzero(gap.any(0)):
        b = np.diff(np.concatenate(([0], gap[:, j].astype(np.int8), [0])))
        for a, z in zip(np.flatnonzero(b == 1), np.flatnonzero(b == -1)):
            if a < 1 or z - a >= max_len or np.isnan(p[a - 1, j]) or np.isnan(p[z - 1, j]) or np.isnan(p[z, j]):
                continue
            one_day = p[z, j] / p[z - 1, j] - 1
            whole = p[z, j] / p[a - 1, j] - 1
            if abs(v[z, j] - one_day) < abs(v[z, j] - whole):
                v[a:z, j] = np.nan_to_num(rpn[a:z, j], nan=0.0)
                n_gaps += 1
                n_cells += int(z - a)
    return pd.DataFrame(v, index=ret.index, columns=ret.columns), n_gaps, n_cells


def set_calendar(ret, coverage_min=DATE_COVERAGE_MIN):
    """
    Step 5. Removes the dates on which fewer than `coverage_min` of the live assets trade.
    The return of those that did trade is compounded with their next observation.
    Returns (panel, removed dates, number of returns merged).
    """
    v = ret.to_numpy(copy=True)
    obs = ~np.isnan(v)
    coverage = obs.sum(1) / np.maximum(_alive(v).sum(1), 1)
    remove = coverage < coverage_min
    carry = np.zeros(v.shape[1])
    merged = 0
    for i in range(len(v)):
        o = obs[i]
        if remove[i]:
            carry[o] = (1 + carry[o]) * (1 + v[i, o]) - 1
            merged += int(o.sum())
            continue
        pending = o & (carry != 0)
        v[i, pending] = (1 + carry[pending]) * (1 + v[i, pending]) - 1
        carry[pending] = 0.0
    out = pd.DataFrame(v, index=ret.index, columns=ret.columns).loc[~remove]
    return out, [str(d.date()) for d in ret.index[remove]], merged


def mark_suspensions(ret, min_len=SUSPENSION_MIN):
    """
    Step 6. Within the life of each asset, runs of `min_len` or more sessions without
    trading (NaN or a return of exactly 0) become NaN. The return of the resumption is
    kept: Eikon gives it accumulated since the last close. Returns (panel, mask of the
    suspended cells, number of runs, number of cells with data set to NaN).
    """
    v = ret.to_numpy(copy=True)
    stopped = (np.isnan(v) | (v == 0)) & _alive(v)
    suspended = np.zeros(v.shape, dtype=bool)
    n_runs = n_cells = 0
    for j in range(v.shape[1]):
        b = np.diff(np.concatenate(([0], stopped[:, j].astype(np.int8), [0])))
        for a, z in zip(np.flatnonzero(b == 1), np.flatnonzero(b == -1)):
            if z - a < min_len:
                continue
            n_runs += 1
            n_cells += int((~np.isnan(v[a:z, j])).sum())
            v[a:z, j] = np.nan
            suspended[a:z, j] = True
    return pd.DataFrame(v, index=ret.index, columns=ret.columns), suspended, n_runs, n_cells


def fill_gaps(ret, suspended=None):
    """Step 7. NaN within the life of the asset -> 0, except the suspended cells of step 6. Returns (panel, cells filled)."""
    v = ret.to_numpy(copy=True)
    gap = np.isnan(v) & _alive(v)
    if suspended is not None:
        gap &= ~suspended
    v[gap] = 0.0
    return pd.DataFrame(v, index=ret.index, columns=ret.columns), int(gap.sum())


def remove_duplicate_members(ret, membership, fraction=DUP_FRACTION, min_days=DUP_MIN_DAYS):
    """
    Step 8. `membership`: matrix of changes (effective date × RIC, 0/1, each row valid until
    the next one). A membership period of an asset is a copy if another member has exactly
    the same (non-zero) return on at least `fraction` of its days with a non-zero return,
    and on at least `min_days`. That period is removed. If two periods are copies of each
    other, the one of the asset whose series ends first is removed.
    Returns (membership, DataFrame of the removed periods).
    """
    m = membership.sort_index().copy()
    cols = [c for c in ret.columns if c in m.columns]
    r = ret[cols]
    day = m[cols].reindex(r.index, method="ffill").fillna(0).to_numpy().astype(bool)
    val = np.where(day & (r.to_numpy() != 0), np.round(r.to_numpy(), 9), np.nan)
    # candidate pairs: the same return on the same day, both being members
    s = pd.DataFrame(val, index=r.index, columns=cols).stack().reset_index()
    s.columns = ["d", "ric", "r"]
    g = s.groupby(["d", "r"])["ric"].agg(list)
    pairs = {}
    for lst in g[g.map(len) > 1]:
        for i in range(len(lst)):
            for k in range(i + 1, len(lst)):
                pairs[(lst[i], lst[k])] = pairs.get((lst[i], lst[k]), 0) + 1
    pos = {c: j for j, c in enumerate(cols)}
    last = r.apply(lambda c: c.last_valid_index())
    remove = {}
    for (a, b), n in pairs.items():
        if n < min_days:
            continue
        for c, o in ((a, b), (b, a)):
            jc, jo = pos[c], pos[o]
            t = np.diff(np.concatenate(([0], day[:, jc].astype(np.int8), [0])))
            for i0, i1 in zip(np.flatnonzero(t == 1), np.flatnonzero(t == -1)):
                nz = ~np.isnan(val[i0:i1, jc])
                same = nz & (val[i0:i1, jc] == val[i0:i1, jo])
                if nz.sum() >= min_days and same.sum() >= fraction * nz.sum():
                    remove.setdefault((a, b), []).append((c, i0, i1, int(same.sum()), int(nz.sum())))
    rows = []
    for (a, b), periods in remove.items():
        if len({p[0] for p in periods}) == 2:            # copies of each other: out the one that ends first
            out = a if last[a] < last[b] else b
            periods = [p for p in periods if p[0] == out]
        for c, i0, i1, n_same, n_nz in periods:
            col = m[c].to_numpy()
            k0 = m.index.searchsorted(r.index[i0], side="right") - 1    # row that opens the period
            k1 = k0
            while k1 < len(col) and col[k1] == 1:
                k1 += 1
            m.iloc[k0:k1, m.columns.get_loc(c)] = 0
            rows.append({"ric": c, "copy_of": b if c == a else a, "start": r.index[i0].date(),
                         "end": r.index[i1 - 1].date(), "same_days": n_same, "days_with_return": n_nz})
    return m, pd.DataFrame(rows, columns=["ric", "copy_of", "start", "end", "same_days", "days_with_return"])


def clean_returns(ret, market, prices=None, fx=None, membership=None, verbose=True, convert=True):
    """
    Raw total returns -> clean ones (steps 0-9). `prices`: panel of adjusted CLOSE
    (close_raw.csv); without it steps 2, 3 and 4 are skipped. `membership`: matrix of
    membership changes (membership.csv); without it step 8 is skipped. `fx`: exchange
    rates, needed if the market converts currency.

    Returns (clean, stats, detail) with detail = {"corporate_actions": DataFrame,
    "repaired_series": dict, "removed_dates": list, "added_sessions": list, "membership":
    matrix of changes after step 8, "duplicates": DataFrame}.
    """
    say = print if verbose else (lambda *a, **k: None)
    ret = ret.astype("float64")
    st = {"raw_cols": int(ret.shape[1]), "raw_days": int(ret.shape[0]), "raw_obs": int(ret.notna().to_numpy().sum())}

    broken = (ret <= -1).any() | ~(ret.isna() | np.isfinite(ret)).all()
    if broken.any():
        raise ValueError(f"[{market}] 0) returns <= -100 % or not finite in {list(ret.columns[broken])}: "
                         f"look at them before cleaning")

    ret, foreign = drop_foreign_lines(ret, market)
    st["foreign_lines"] = foreign
    if foreign:
        say(f"[{market}] 1) foreign lines dropped: {foreign}")

    repaired, cases = {}, pd.DataFrame(columns=["ric", "date", "r_total", "r_price"])
    added, n_gaps, n_cells_px = [], 0, 0
    if prices is not None:
        prices = prices.reindex(columns=[c for c in ret.columns if c in prices])
        st["with_price"] = int(prices.shape[1])
        rp = price_returns(prices, ret.index)
        ret, repaired = repair_other_instrument(ret, rp)
        if repaired:
            say(f"[{market}] 2) series replaced by the price return: {repaired}")
        ret, cases = repair_corporate_actions(ret, rp)
        say(f"[{market}] 3) {len(cases)} corporate-action returns replaced by the price return "
            f"({st['with_price']} of {ret.shape[1]} RICs have a price)")
        ret, added = add_skipped_sessions(ret, prices)
        ret, n_gaps, n_cells_px = fill_skipped_days(ret, prices)
        say(f"[{market}] 4) days the total return skips: {len(added)} whole sessions added {added}; "
            f"{n_gaps} gaps ({n_cells_px} cells) with the price return")
    else:
        st["with_price"] = 0
        say(f"[{market}] WARNING: no price panel -> steps 2, 3 and 4 skipped")
    st.update({"repaired_series": repaired, "corporate_actions": int(len(cases)), "added_sessions": added,
               "gaps_with_price": n_gaps, "cells_with_price": n_cells_px})

    ret, removed, merged = set_calendar(ret)
    st["removed_dates"], st["merged_returns"] = len(removed), merged
    say(f"[{market}] 5) calendar: {len(removed)} dates removed, {merged} returns merged with the next observation")

    ret, suspended, n_susp, n_cells = mark_suspensions(ret)
    st["suspensions"], st["suspension_cells"] = n_susp, n_cells
    say(f"[{market}] 6) {n_susp} suspensions (>= {SUSPENSION_MIN} sessions without trading): "
        f"{n_cells} cells with data set to NaN")

    ret, n_filled = fill_gaps(ret, suspended)
    st["gaps_filled"] = n_filled
    say(f"[{market}] 7) {n_filled} cells of short gaps set to 0")

    duplicates = pd.DataFrame(columns=["ric", "copy_of", "start", "end", "same_days", "days_with_return"])
    if membership is not None:
        membership, duplicates = remove_duplicate_members(ret, membership)
        say(f"[{market}] 8) duplicated membership periods removed: {len(duplicates)} "
            f"{duplicates[['ric', 'copy_of', 'start', 'end']].values.tolist()}")
    st["duplicate_periods"] = int(len(duplicates))

    currency = MARKETS[market].currency if (convert and market in MARKETS) else None
    st["currency"] = currency or "local"
    if currency:
        if fx is None:
            raise RuntimeError(f"[{market}] converts to {currency} and there are no exchange rates (download_fx.py).")
        ret, by_currency = convert_currency(ret, fx, base=currency)
        st["currencies"] = {k: int(n) for k, n in by_currency.items()}
        say(f"[{market}] 9) converted to {currency}: {st['currencies']}")

    empty = ret.isna().all()
    if empty.any():
        ret = ret.loc[:, ~empty]
    st["empty_series_dropped"] = int(empty.sum())
    ret.index.name = "Date"
    st.update({"final_cols": int(ret.shape[1]), "final_days": int(ret.shape[0]),
               "final_obs": int(ret.notna().to_numpy().sum())})
    return ret, st, {"corporate_actions": cases, "repaired_series": repaired, "removed_dates": removed,
                     "added_sessions": added, "membership": membership, "duplicates": duplicates}
