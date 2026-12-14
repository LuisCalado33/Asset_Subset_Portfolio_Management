"""
Point-in-time composition of an index: who was a member on every day of the sample.

Source. Eikon's direct snapshot of a composition (TR.IndexConstituentRIC with SDate) only
has recent history (S&P 500 and TSX from some year between 2008 and 2016, STOXX 600 only
2025) and, for the Nikkei, only returns the survivors. The source is therefore the log of
joiners and leavers of the index (TR.IndexJLConstituent*), with the effective date of each
change. The composition is rebuilt backwards from today's (the chain 0#.X) and forwards
from the first snapshot of the log, and an asset is a member on the days on which both
reconstructions say so (`entry_rule`). The direct snapshots are only used to validate.
Delisted RICs carry '^<month><year>' (XYZ.N^B10: delisted in February 2010) and their data
are requested with it like those of a live one.

Corrections (corrections/). The log has gaps: changes that are missing. Backwards, a
missing JOINER puts the company in too early (a false member, the dangerous error: the
model would invest in a "future member"); a missing LEAVER takes it out too early (a lost
member, the safe direction). Two tables, with their source, and no data file edited by hand:

    added_events.csv     joiners and leavers missing from the log and documented by an
                         external source (CRSP, Nikkei's list of changes). They are added to
                         the log before the reconstruction.
    ric_equivalences.csv RIC of the log -> RIC of the universe, for a company that changes
                         its RIC without a change in the log and that the root does not catch.
                         Empty in the paper.

Entry rule (`entry_rule`): a company is a member on a day only if its last recorded change
before that day is a joiner. The composition is also rebuilt forwards from the first
snapshot of the log, and both reconstructions must agree. With a complete log they
coincide; when a change is missing, each one fails in a different direction, and
requiring both always leaves the error in the safe one:
    · a missing joiner: backwards it enters too early, forwards it never enters;
    · a missing leaver: forwards it stays forever, backwards it leaves too early.
Companies that change RIC without a recorded change are followed by the root of the RIC
(what comes before the '.' or the '^', e.g. SIEGn.F in 1998 -> SIEGn.DE today) when the
name matches too, and by ric_equivalences.csv otherwise.
"""
import json
import os
import re

import numpy as np
import pandas as pd

from . import eikon_api as api
from .markets import MARKETS

CORRECTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrections")
# Since 1980, so that the log carries its starting snapshot: on the day Eikon starts to
# follow the index every member appears as a joiner (S&P 500 30-Dec-1994, Nikkei
# 1-Jan-1992, STOXX 600 12-Aug-1998, S&P/TSX 25-Sep-2000). The entry rule needs it.
LOG_START = "1980-01-01"
# Dates of the direct snapshots requested to validate the reconstruction: 1 January of
# every year of the sample (the composition itself is computed at every change date).
SNAPSHOT_DATES = [f"{y}-01-01" for y in range(int(api.START_DATE[:4]), int(api.END_DATE[:4]))]
# If the first and the last composition overlap more than this (Jaccard), the log is empty
# or truncated: in 24 years the turnover of any of these indices is far larger.
PIT_JACCARD_MAX = 0.95
# Range downloaded for each RIC: from BEFORE its first day as a member to AFTER its last,
# rounded outwards to whole calendar years. 14 months are ~290 sessions in any calendar,
# enough for the 252 sessions of the feature window before the first eligible day; one
# year after the last one covers the last holding period and leaves a margin for the
# cleaning. Outside that range the asset is never eligible.
BEFORE = pd.DateOffset(months=14)
AFTER = pd.DateOffset(years=1)

_GENERIC = re.compile(r"\b(inc|corp|corporation|co|company|ltd|plc|the|ord|ag|se|sa|nv|oyj|ab|asa|spa|"
                      r"hldgs?|holdings?|group|grp|intl|international|registered|reg|shs|n)\b")


def net_by_day(events):
    """
    Collapses the changes of the same RIC on the same date into their net effect. The log
    sometimes has a joiner and a leaver of the same RIC on the same day (spin-offs that
    enter and leave on the day, reclassifications of a member that does not leave): the
    state before is the state after, but undoing both changes one by one would make it
    depend on the order they are listed in. Joiners minus leavers: if 0 the group goes, if
    not a single change with that sign remains. Returns (net events, number removed).
    """
    s = pd.Series(np.where(events["change"] == "Joiner", 1, -1), index=events.index)
    net = s.groupby([events["date"], events["ric"]], dropna=False).transform("sum")
    first = ~events.duplicated(["date", "ric"])
    out = events[first & (net != 0)].copy()
    out["change"] = np.where(net[out.index] > 0, "Joiner", "Leaver")
    out = out.sort_values("date", kind="stable").reset_index(drop=True)
    return out, len(events) - len(out)


def reconstruct_backwards(anchor, anchor_date, events, dates):
    """
    {date: set of RICs}: the composition on each of `dates`, from `anchor` (the composition
    on `anchor_date`) undoing backwards the changes after each date: a later joiner is
    removed, a later leaver is put back. Dates are effective, so the composition on d
    includes the changes dated d.

    Also returns the inconsistencies of the log: a leaver of a RIC that, just after, is in
    (a joiner is missing) or a joiner of a RIC that, just after, is out (a leaver is
    missing). They cannot be fixed without the date of the missing change and are counted.
    """
    ev, _ = net_by_day(events[events["date"] <= pd.Timestamp(anchor_date)])
    ev = ev.iloc[::-1]                                   # from the most recent to the oldest
    members, out, inconsistencies = set(anchor), {}, []
    it = iter(ev.itertuples(index=False))
    e = next(it, None)
    for d in sorted(dates, key=pd.Timestamp, reverse=True):
        t = pd.Timestamp(d)
        while e is not None and e.date > t:
            if e.change == "Joiner":
                if e.ric not in members:
                    inconsistencies.append((str(e.date.date()), e.ric, "joiner while out"))
                members.discard(e.ric)
            else:
                if e.ric in members:
                    inconsistencies.append((str(e.date.date()), e.ric, "leaver while in"))
                members.add(e.ric)
            e = next(it, None)
        out[d] = set(members)
    return out, inconsistencies


def change_dates(events, start=api.START_DATE, end=api.END_DATE):
    """`start` and every effective date of a change in (start, end): between two consecutive ones the composition is constant."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ev, _ = net_by_day(events)
    d = ev.loc[(ev["date"] > start) & (ev["date"] < end), "date"]
    return [start] + list(pd.DatetimeIndex(d.unique()).sort_values())


def to_periods(composition, names=None):
    """
    {change date: set of RICs} -> membership periods [ric, name, start, end]: the RIC is a
    member on the days of [start, end). `end` is the first day out and NaT if it is still
    a member at the end of the sample; a RIC that leaves and comes back has several rows.
    """
    open_, rows, previous = {}, [], set()
    for d in sorted(composition, key=pd.Timestamp):
        current = composition[d]
        for r in current - previous:
            open_[r] = pd.Timestamp(d)
        for r in previous - current:
            rows.append((r, open_.pop(r), pd.Timestamp(d)))
        previous = current
    rows += [(r, d, pd.NaT) for r, d in open_.items()]
    periods = pd.DataFrame(rows, columns=["ric", "start", "end"])
    periods["end"] = pd.to_datetime(periods["end"])
    periods.insert(1, "name", periods["ric"].map(names or {}))
    return periods.sort_values(["start", "ric"], kind="stable").reset_index(drop=True)


def members_on(periods, date):
    """Set of RICs that are members of the index on `date`."""
    t = pd.Timestamp(date)
    inside = (periods["start"] <= t) & (periods["end"].isna() | (periods["end"] > t))
    return set(periods.loc[inside, "ric"])


def normalize_anchor(chain, known):
    """
    Names of today's chain -> those of the log. Fixes one measured oddity: the STOXX 600
    chain brings some RICs with an extra digit (AMUN.PA1) while the log, the snapshots and
    the data use AMUN.PA. The final digit of the suffix is removed only if the name without
    it is known (in the log or a snapshot) and the original is not.
    """
    out = []
    for r in chain:
        m = re.match(r"^(.*\.[A-Za-z]+)\d+$", r)
        out.append(m.group(1) if m and r not in known and m.group(1) in known else r)
    return out


# ── Corrections and entry rule ────────────────────────────────────────────────────────

def load_corrections(market):
    """(added events [date, ric, name, change, source], {RIC of the log: RIC of the universe}) of a market."""
    def read(name):
        path = os.path.join(CORRECTIONS_DIR, name)
        if not os.path.exists(path):
            return pd.DataFrame()
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        return d[d["market"] == market].reset_index(drop=True)

    added = read("added_events.csv")
    if len(added):
        added["date"] = pd.to_datetime(added["date"])
        unknown = set(added["change"]) - {"Joiner", "Leaver"}
        if unknown:
            raise RuntimeError(f"added_events.csv: unknown change {unknown}")
    eq = read("ric_equivalences.csv")
    return added, (dict(zip(eq["log_ric"], eq["ric"])) if len(eq) else {})


def _root(ric):
    return re.split(r"[.^]", str(ric))[0]


def _words(s):
    return _GENERIC.sub(" ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).split()


def _same_name(a, b):
    """Whether two Eikon names are the same company: the words of the shorter one (without
    generic words, those of 3 letters or more) are in the other one, or start one of its
    words. Empty names: cannot tell (False)."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb or "nan" in (wa[0], wb[0]):
        return False
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    short = [w for w in short if len(w) >= 3] or short
    return all(any(y.startswith(w) or w.startswith(y) for y in long_) for w in short)


def company_keys(events, periods, equivalences, window_days=10):
    """
    {RIC of the log: RIC of the universe} for the RICs of the log that are not columns of
    the universe but are the same company with another line or a changed RIC:
      · a row of ric_equivalences.csv;
      · same root and same name: Frankfurt lines `.F` in 1998 against Xetra `.DE` today,
        `5202.T^I26` -> `5202.T`; if the RIC of the universe has no name, a unique root;
      · same exact name, with its first joiner within `window_days` of the start of a
        period or of a leaver of the RIC of the universe, which stays in afterwards (a change
        of line on the day: STMicro from Paris to Milan in 2004, the lines of Shell in 2005).
    RICs of the universe are left as they are: two RICs of the universe with the same root
    (DEB.L^L03 and DEB.L^D19, two Debenhams) are different companies. Since the forward
    reconstruction is "in if any of its lines is in", a match can only extend the forward
    membership of a company, never cut it.
    """
    universe = set(periods["ric"])
    names = periods.groupby("ric")["name"].first().to_dict()
    by_root, by_name = {}, {}
    for r in universe:
        by_root.setdefault(_root(r), []).append(r)
        key = " ".join(_words(names.get(r, "")))
        if key and key != "nan":
            by_name.setdefault(key, []).append(r)
    leavers = events[events["change"] == "Leaver"].groupby("ric")["date"].apply(list).to_dict()
    starts = periods.groupby("ric")["start"].apply(list).to_dict()
    ends = periods.groupby("ric")["end"].max().to_dict()
    still_in = periods.groupby("ric")["end"].apply(lambda s: s.isna().any()).to_dict()
    first_joiner = events[events["change"] == "Joiner"].groupby("ric")["date"].min().to_dict()
    w = pd.Timedelta(days=window_days)
    mapping = {}
    for r, n in events.drop_duplicates("ric")[["ric", "name"]].itertuples(index=False):
        if r in universe:
            continue
        if r in equivalences:
            mapping[r] = equivalences[r]
            continue
        root = by_root.get(_root(r), [])
        candidates = [u for u in root if _same_name(n, names.get(u, ""))]
        if not candidates and len(root) == 1 and not _words(names.get(root[0], "")):
            candidates = root
        if len(candidates) == 1:
            mapping[r] = candidates[0]
            continue
        f = first_joiner.get(r)
        if f is None:
            continue
        candidates = []
        for u in by_name.get(" ".join(_words(n)), []):
            near = [d for d in starts.get(u, []) + leavers.get(u, []) if abs(d - f) <= w]
            stays = still_in.get(u) or (pd.notna(ends.get(u)) and ends[u] > f + w)
            if near and stays:
                candidates.append(u)
        if len(candidates) == 1:
            mapping[r] = candidates[0]
    return mapping


def _merge(spans):
    """Merges spans [(start, end)] that overlap or touch (end NaT = open)."""
    far = pd.Timestamp("2262-01-01")
    out = []
    for a, b in sorted((a, far if pd.isna(b) else b) for a, b in spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(a, pd.NaT if b == far else b) for a, b in out]


def forward_spans(events, mapping):
    """
    {RIC of the universe: [(start, end), ...]} rebuilding FORWARDS from the starting
    snapshot, line by line: each RIC is in after a joiner and out after a leaver (a leaver
    while out or a joiner while in change nothing; changes of the same RIC and day are
    netted). A company is in if any of its lines is: the RICs of the log that `mapping`
    assigns to a RIC of the universe add their spans to its own.
    """
    ev, _ = net_by_day(events)
    inside, by_ric = {}, {}
    for e in ev.itertuples(index=False):
        if e.change == "Joiner" and e.ric not in inside:
            inside[e.ric] = e.date
        elif e.change == "Leaver" and e.ric in inside:
            by_ric.setdefault(e.ric, []).append((inside.pop(e.ric), e.date))
    for r, d in inside.items():
        by_ric.setdefault(r, []).append((d, pd.NaT))
    out = {}
    for r, spans in by_ric.items():
        out.setdefault(mapping.get(r, r), []).extend(spans)
    return {k: _merge(v) for k, v in out.items()}


def entry_rule(periods, events, mapping):
    """
    Periods (backward reconstruction) ∩ forward spans: a RIC is a member only on the days
    on which both reconstructions say so. Returns (filtered periods, removed), with
    `removed` = [ric, name, start, end] of every span that is lost, for auditing.
    """
    forward = forward_spans(events, mapping)
    far = pd.Timestamp("2262-01-01")
    sample_end = pd.Timestamp(api.END_DATE)    # where the backward reconstruction ends
    rows, removed = [], []
    for p in periods.itertuples(index=False):
        h = far if pd.isna(p.end) else p.end
        pieces = []
        for a, b in forward.get(p.ric, []):
            b = far if (pd.isna(b) or b >= sample_end) else b
            lo, hi = max(p.start, a), min(h, b)
            if lo < hi:
                pieces.append((lo, hi))
        for lo, hi in pieces:
            rows.append((p.ric, p.name, lo, pd.NaT if hi == far else hi))
        cursor = p.start                        # what is outside the pieces is lost
        for lo, hi in sorted(pieces) + [(h, h)]:
            if cursor < lo:
                removed.append((p.ric, p.name, cursor, pd.NaT if lo == far else lo))
            cursor = max(cursor, hi)
    cols = ["ric", "name", "start", "end"]
    kept, lost = pd.DataFrame(rows, columns=cols), pd.DataFrame(removed, columns=cols)
    kept["end"], lost["end"] = pd.to_datetime(kept["end"]), pd.to_datetime(lost["end"])
    return (kept.sort_values(["start", "ric"], kind="stable").reset_index(drop=True),
            lost.sort_values(["start", "ric"], kind="stable").reset_index(drop=True))


# ── Composition of a market ───────────────────────────────────────────────────────────

def _read_snapshot(path):
    # dtype=str and keep_default_na=False so that a name such as "NA" is not NaN
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values={"ric": [""]})


def build_composition(market, raw_dir, force=False, offline=False):
    """
    Membership periods of `market` (see `to_periods`), rebuilt from today's chain and the
    log of joiners and leavers at every change date of [START_DATE, END_DATE), with the
    corrections and the entry rule.

    Cache in raw_dir/_composition/: anchor.json (today's chain and its date) and
    index_changes.csv (the log), saved together and dated (a chain of one day and a log of
    another would misplace the changes in between), and snapshot_<date>.csv (direct
    snapshots, only to validate; snapshot_<date>.empty if Eikon has none). `force` requests
    them again; `offline` uses only the cache.

    Returns (periods, info) with the validation against the snapshots, the inconsistencies
    of the log and what the corrections did, for meta.json.
    """
    spec = MARKETS[market]
    cache = os.path.join(raw_dir, "_composition")
    os.makedirs(cache, exist_ok=True)
    p_anchor, p_log = os.path.join(cache, "anchor.json"), os.path.join(cache, "index_changes.csv")

    if force or not (os.path.exists(p_anchor) and os.path.exists(p_log)):
        if offline:
            raise RuntimeError(f"[{market}] --offline without a cached composition in {cache}.")
        today = pd.Timestamp.today().normalize()
        events = api.get_index_changes(spec.index, LOG_START, today.strftime("%Y-%m-%d"))
        chain = api.get_chain(spec.chain)
        events.to_csv(p_log, index=False)
        with open(p_anchor, "w", encoding="utf-8") as f:
            json.dump({"date": str(today.date()), "chain": spec.chain, "rics": chain, "log_start": LOG_START},
                      f, ensure_ascii=False, indent=1)
    events = pd.read_csv(p_log, dtype={"ric": str, "name": str, "change": str}, parse_dates=["date"],
                         keep_default_na=False, na_values={"ric": [""]})
    with open(p_anchor, encoding="utf-8") as f:
        anchor = json.load(f)
    n_log = len(events)
    added, equivalences = load_corrections(market)
    if len(added):
        events = pd.concat([events, added[["date", "ric", "name", "change"]]], ignore_index=True) \
            .sort_values("date", kind="stable").reset_index(drop=True)

    # Direct snapshots of 1 January, only to validate (and for the names); many do not exist
    snapshots, requested = {}, 0
    for d in SNAPSHOT_DATES:
        p_ok, p_empty = os.path.join(cache, f"snapshot_{d}.csv"), os.path.join(cache, f"snapshot_{d}.empty")
        if not force and os.path.exists(p_ok):
            snapshots[d] = _read_snapshot(p_ok)
            continue
        if (not force and os.path.exists(p_empty)) or offline:
            continue
        requested += 1
        try:
            snap = api.get_constituents_at(spec.index, d)
            snap.to_csv(p_ok, index=False)
            snapshots[d] = snap
        except RuntimeError:
            open(p_empty, "w").close()

    known = set(events["ric"]) | {r for s in snapshots.values() for r in s["ric"].dropna()}
    anchor_rics = normalize_anchor(anchor["rics"], known)
    dates = change_dates(events)
    composition, inconsistencies = reconstruct_backwards(anchor_rics, anchor["date"], events, dates)
    _, netted = net_by_day(events)

    names = {}
    for s in snapshots.values():
        names.update({r: n for r, n in zip(s["ric"], s["name"]) if pd.notna(r) and n})
    names.update({r: n for r, n in zip(events["ric"], events["name"]) if n})
    backwards = to_periods(composition, names)
    mapping = company_keys(events, backwards, equivalences)
    periods, removed = entry_rule(backwards, events, mapping)
    removed.to_csv(os.path.join(cache, "entry_rule_removed.csv"), index=False, date_format="%Y-%m-%d")
    pd.DataFrame(sorted(mapping.items()), columns=["log_ric", "ric"]).to_csv(
        os.path.join(cache, "entry_rule_equivalences.csv"), index=False)

    validation = []
    for d in SNAPSHOT_DATES:
        rebuilt = members_on(periods, d)
        if d not in snapshots:
            validation.append({"date": d, "rebuilt": len(rebuilt), "snapshot": None})
            continue
        real = set(snapshots[d]["ric"].dropna())
        only_rebuilt = rebuilt - real
        validation.append({"date": d, "rebuilt": len(rebuilt), "snapshot": len(real), "common": len(rebuilt & real),
                           "only_snapshot": len(real - rebuilt), "only_rebuilt": len(only_rebuilt),
                           "only_rebuilt_delisted": sum("^" in r for r in only_rebuilt)})
    sizes = [int(v) for v in membership_table(periods).sum(axis=1)]
    info = {"method": "daily reconstruction from the joiners/leavers log + entry rule",
            "anchor_date": anchor["date"], "anchor_chain": anchor["chain"], "anchor_size": len(anchor["rics"]),
            "anchor_renamed": {a: b for a, b in zip(anchor["rics"], anchor_rics) if a != b},
            "log_events": int(n_log), "added_events": int(len(added)),
            "entry_rule": {"ric_equivalences": int(len(mapping)), "spans_removed": int(len(removed)),
                           "rics_affected": int(removed["ric"].nunique()), "periods_before": int(len(backwards))},
            "events": int(len(events)), "events_from": str(events["date"].min().date()),
            "events_netted_same_day": int(netted), "inconsistencies": len(inconsistencies),
            "inconsistency_examples": inconsistencies[:20], "change_dates": len(dates),
            "periods": int(len(periods)), "union": int(periods["ric"].nunique()),
            "size_min": int(min(sizes)), "size_max": int(max(sizes)), "validation": validation}
    print(f"  [{market}] composition: anchor {anchor['chain']} of {anchor['date']} ({len(anchor['rics'])} RICs) + "
          f"{len(events)} joiners/leavers since {info['events_from']} ({netted} netted) | {len(dates)} change "
          f"dates, {min(sizes)}-{max(sizes)} members | {len(inconsistencies)} inconsistencies in the log | "
          f"validation snapshots: {len(snapshots)} of {len(SNAPSHOT_DATES)} ({requested} requested)")
    print(f"  [{market}] corrections: {len(added)} added events | entry rule: {removed['ric'].nunique()} RICs "
          f"lose {len(removed)} spans ({len(mapping)} RICs of the log followed by root or equivalence)")
    return periods, info


def check_composition(market, periods):
    """
    Raises RuntimeError if the first and the last composition are almost the same (the log
    is empty or truncated: not a point-in-time universe). Returns the non-fatal warnings:
    one per year with change dates whose number of members is outside expected_size.
    """
    warnings = []
    lo, hi = MARKETS[market].expected_size
    m = membership_table(periods)
    size = m.sum(axis=1)
    outside = size[(size < lo) | (size > hi)]
    for year, g in outside.groupby(outside.index.year):
        warnings.append(f"{year}: {len(g)} of {int((size.index.year == year).sum())} change dates with "
                        f"{int(g.min())}-{int(g.max())} members, outside the expected [{lo}, {hi}]")
    if len(m) >= 2:
        a, b = set(m.columns[m.iloc[0].to_numpy() == 1]), set(m.columns[m.iloc[-1].to_numpy() == 1])
        jaccard = len(a & b) / max(1, len(a | b))
        if jaccard > PIT_JACCARD_MAX:
            raise RuntimeError(f"[{market}] the compositions of {m.index[0].date()} and {m.index[-1].date()} "
                               f"overlap {jaccard:.0%}: the log looks empty or truncated.")
    return warnings


def membership_table(periods):
    """
    Periods -> membership matrix: one row per date on which the composition changes (the
    first, START_DATE) and one column per RIC, 1 if a member. Each row holds from its date
    (included) to the next one.
    """
    dates = pd.DatetimeIndex(sorted(set(periods["start"]) | set(periods["end"].dropna())), name="Date")
    rics = sorted(periods["ric"].unique())
    col = {r: j for j, r in enumerate(rics)}
    a = np.zeros((len(dates), len(rics)), dtype="int8")
    for p in periods.itertuples(index=False):
        i0 = dates.searchsorted(p.start)
        i1 = len(dates) if pd.isna(p.end) else dates.searchsorted(p.end)
        a[i0:i1, col[p.ric]] = 1
    return pd.DataFrame(a, index=dates, columns=rics)


def save_composition(raw_dir, periods):
    """Writes constituents.csv (periods) and membership.csv (matrix). Returns the matrix."""
    periods.to_csv(os.path.join(raw_dir, "constituents.csv"), index=False, date_format="%Y-%m-%d")
    membership = membership_table(periods)
    membership.to_csv(os.path.join(raw_dir, "membership.csv"), date_format="%Y-%m-%d")
    return membership


def load_composition(raw_dir):
    """Membership periods of constituents.csv (written by `python -m data_pipeline.download --universe pit`)."""
    path = os.path.join(raw_dir, "constituents.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No {path}: download the point-in-time composition first.")
    p = pd.read_csv(path, dtype=str, keep_default_na=False, na_values={"ric": [""], "start": [""], "end": [""]})
    p["start"], p["end"] = pd.to_datetime(p["start"]), pd.to_datetime(p["end"])
    return p


def download_ranges(periods, start=api.START_DATE, end=api.END_DATE):
    """
    {ric: (lo, hi)}: the range to download of every RIC of the union of members, from
    BEFORE its first day as a member to AFTER its last, rounded outwards to calendar years
    and cut to [start, end] (to `end` if it is still a member). A RIC that leaves and comes
    back gets a single range. Sorted by first entry (the oldest members first).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    g = periods.groupby("ric", sort=False)
    first = g["start"].min().sort_values(kind="stable")
    still_in = g["end"].apply(lambda s: s.isna().any())
    last_out = g["end"].max()                     # first day out after its last period
    ranges = {}
    for ric, d in first.items():
        lo = max(start, pd.Timestamp((d - BEFORE).year, 1, 1))
        if still_in[ric]:
            hi = end
        else:
            last_day = last_out[ric] - pd.Timedelta(days=1)
            hi = min(end, pd.Timestamp((last_day + AFTER).year + 1, 1, 1))
        ranges[ric] = (lo, hi)
    return ranges
