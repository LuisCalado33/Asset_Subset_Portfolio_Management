"""
Requests to Refinitiv/LSEG Eikon and the resumable cache of the downloads.

Requirements: the `eikon` package (requirements-eikon.txt) and a Workspace/Eikon desktop
session open and logged in (the API talks to it through localhost:9000), with an app key
in the environment variable EIKON_APP_KEY (created with the App Key Generator of
Workspace).

API limits that shape the code:
    - get_timeseries (prices): at most MAX_POINTS points per request, the most recent
      ones -> paged backwards;
    - get_data (total return): long ranges time out -> chunks of CHUNK_YEARS years;
    - the daily quota is finite: every RIC is requested only over the range it needs and
      every series is cached, so that a download can be resumed the next day.
"""
import glob
import os
import re
import time

import pandas as pd

# eikon 1.1.18 calls pd.to_numeric(errors="ignore"), an option removed in pandas 2.2.
# It is emulated (try to convert; return the input if it fails) before importing eikon.
_to_numeric = pd.to_numeric


def _patched_to_numeric(arg, errors="raise", downcast=None, **kwargs):
    if errors == "ignore":
        try:
            return _to_numeric(arg, errors="raise", downcast=downcast)
        except (ValueError, TypeError):
            return arg
    return _to_numeric(arg, errors=errors, downcast=downcast)


pd.to_numeric = _patched_to_numeric
try:
    import eikon as ek   # noqa: E402
except ImportError:      # the cache can still be used offline
    ek = None

START_DATE = "2001-01-01"
END_DATE = "2026-01-01"

# Daily total return (dividends reinvested). Some accounts expose variants of the field.
TOTAL_RETURN_FIELD = os.environ.get("EIKON_TR_FIELD", "TR.TotalReturn")
RETURN_IN_PERCENT = True     # TR.TotalReturn comes in percent (1.23 = +1.23%); it is stored as a fraction
TR_FREQ = "D"
CHUNK_YEARS = 10             # get_data requests of at most 10 years

# CLOSE (split-adjusted, without dividends) is used by the cleaning (steps 2-4). It is
# requested together with VOLUME, as in the downloads of the paper, so that both come with
# the same split adjustment; only CLOSE is used.
PRICE_FIELD = "CLOSE"
PRICE_REQUEST = ("VOLUME", PRICE_FIELD)
MAX_POINTS = 3000            # get_timeseries: rows × columns <= 3000 per request

_connected = False


def connect():
    """Sets the app key of the session (once). Needs Workspace/Eikon open and logged in."""
    global _connected
    if ek is None:
        raise RuntimeError("The `eikon` package is missing (pip install -r requirements-eikon.txt).")
    key = os.environ.get("EIKON_APP_KEY")
    if not key:
        raise RuntimeError("Set the environment variable EIKON_APP_KEY to your Eikon app key "
                           "(App Key Generator of Workspace).")
    if not _connected:
        ek.set_app_key(key)
        _connected = True


def _retry(request, label, max_retries=2, sleep_s=1.0):
    """Calls request() up to max_retries + 1 times, with a linear backoff."""
    for attempt in range(max_retries + 1):
        try:
            return request()
        except Exception as e:                           # noqa: BLE001
            if attempt == max_retries:
                raise RuntimeError(f"{label}: {e}") from e
            time.sleep(sleep_s * (attempt + 1))


def clean_ric(v):
    """A RIC cell as returned by get_data -> str, or None if empty."""
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "none", "<na>") else None


def get_chain(chain):
    """RICs of the current constituents of a chain (unique, in a stable order)."""
    df, err = ek.get_data(chain, ["TR.RIC"])
    if df is None or "RIC" not in df.columns:
        raise RuntimeError(f"Could not get the constituents of {chain}: {err}")
    rics = [r for r in (clean_ric(v) for v in df["RIC"]) if r]
    return list(dict.fromkeys(rics))


def get_constituents_at(index_ric, date):
    """
    Snapshot of the composition of `index_ric` (e.g. '.SPX') on `date` ('YYYY-MM-DD'), only
    used to validate the reconstruction: DataFrame [ric, name], one row per member (ric is
    None if Eikon knows the member but gives it no RIC). Raises RuntimeError if the answer
    is empty or has no RIC: that is a failure of the field, not an index without members.
    """
    df, err = _retry(lambda: ek.get_data(index_ric, ["TR.IndexConstituentRIC", "TR.IndexConstituentName"],
                                         {"SDate": date}), f"{index_ric} @ {date}")
    if df is None or not len(df):
        raise RuntimeError(f"{index_ric} @ {date}: empty answer ({err})")
    cols = [c for c in df.columns if str(c).strip().lower() != "instrument"]
    ric_col = next((c for c in cols if "ric" in str(c).lower()), cols[0] if cols else None)
    name_col = next((c for c in cols if "name" in str(c).lower() and c != ric_col), None)
    if ric_col is None:
        raise RuntimeError(f"{index_ric} @ {date}: no RIC column ({list(df.columns)})")
    out = pd.DataFrame({"ric": [clean_ric(v) for v in df[ric_col]],
                        "name": ([None if pd.isna(v) else str(v).strip() for v in df[name_col]]
                                 if name_col is not None else None)})
    if out["ric"].isna().all():
        raise RuntimeError(f"{index_ric} @ {date}: no RIC in the answer ({err})")
    return out[~(out["ric"].notna() & out["ric"].duplicated())].reset_index(drop=True)


def get_index_changes(index_ric, start, end):
    """
    Log of joiners and leavers of the index between `start` and `end`, in one request:
    DataFrame [date, ric, name, change] with change in {"Joiner", "Leaver"} and the
    effective date of each change, sorted by date. Delisted RICs carry '^'. Raises
    RuntimeError if there is no event: Eikon does not have the log of that index.
    """
    # (sic: the fourth field is spelled like this in Eikon)
    fields = ["TR.IndexJLConstituentChangeDate", "TR.IndexJLConstituentRIC", "TR.IndexJLConstituentName",
              "TR.IndexJLConstituentituentChange"]
    df, err = _retry(lambda: ek.get_data(index_ric, fields, {"SDate": start, "EDate": end, "IC": "B"}),
                     f"{index_ric} joiners/leavers")
    if df is None or not len(df):
        raise RuntimeError(f"{index_ric}: no log of joiners and leavers ({err})")
    cols = [c for c in df.columns if str(c).strip().lower() != "instrument"]
    col = lambda pattern: next((c for c in cols if pattern in str(c).lower()), None)   # noqa: E731
    c_date, c_ric, c_name, c_change = col("date"), col("ric"), col("name"), col("change")
    if None in (c_date, c_ric, c_change):
        raise RuntimeError(f"{index_ric}: unexpected columns in the log ({list(df.columns)})")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[c_date], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize(),
        "ric": [clean_ric(v) for v in df[c_ric]],
        "name": ([None if pd.isna(v) else str(v).strip() for v in df[c_name]] if c_name is not None else None),
        "change": df[c_change].astype(str).str.strip()})
    out = out[out["date"].notna() & out["ric"].notna()]
    if out.empty:
        raise RuntimeError(f"{index_ric}: no log of joiners and leavers ({err})")
    unknown = sorted(set(out["change"]) - {"Joiner", "Leaver"})
    if unknown:
        raise RuntimeError(f"{index_ric}: unknown kinds of change {unknown}")
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def _no_data(e):
    """
    Whether an Eikon exception means "this RIC has no data here" (before the IPO, after
    the delisting, unknown RIC): a valid answer, cached as empty. Any other exception
    (network, timeout, daily quota) is raised again, so that it is requested on resuming.
    """
    msg = str(e).lower()
    return "no data" in msg or "not found" in msg or "invalid ric" in msg


def fetch_total_return(ric, start, end):
    """
    Daily total returns (fraction: 0.0123 = +1.23%) of a RIC over [start, end], in chunks
    of CHUNK_YEARS years. A Series indexed by date, without NaN; empty if the RIC has no data.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    parts, lo = [], start
    while lo < end:
        hi = min(lo + pd.DateOffset(years=CHUNK_YEARS) - pd.Timedelta(days=1), end)
        df = None
        for attempt in range(3):
            try:
                df, _ = ek.get_data([ric], [f"{TOTAL_RETURN_FIELD}.date", TOTAL_RETURN_FIELD],
                                    {"SDate": lo.strftime("%Y-%m-%d"), "EDate": hi.strftime("%Y-%m-%d"),
                                     "Frq": TR_FREQ})
                break
            except Exception as e:                       # noqa: BLE001
                if _no_data(e):
                    break
                if attempt == 2:
                    raise RuntimeError(f"{lo.date()}..{hi.date()}: {e}") from e
                time.sleep(attempt + 1)
        if df is not None and len(df):
            cols = [c for c in df.columns if str(c).strip().lower() != "instrument"]
            date_col = next((c for c in cols if "date" in str(c).strip().lower()), None)
            val_col = next((c for c in cols if c != date_col), None)
            if date_col is not None and val_col is not None:
                s = pd.Series(pd.to_numeric(df[val_col], errors="coerce").to_numpy(),
                              index=pd.to_datetime(df[date_col], errors="coerce", utc=True))
                s = s[s.index.notna()]
                s.index = s.index.tz_localize(None).normalize()
                s = s.dropna()
                if len(s):
                    parts.append(s)
        lo = hi + pd.Timedelta(days=1)
    if not parts:
        return pd.Series(dtype="float64", name=ric)
    full = pd.concat(parts)
    full = full[~full.index.duplicated(keep="first")].sort_index()
    if RETURN_IN_PERCENT:
        full = full / 100.0
    full.name = ric
    return full


def fetch_prices(ric, start, end, fields=PRICE_REQUEST):
    """
    Daily history of `fields` of a RIC over [start, end], paging backwards (get_timeseries
    gives at most MAX_POINTS = rows × columns points, the most recent ones). A DataFrame
    indexed by date with one column per field; empty if the RIC has no data.
    """
    fields = list(fields)
    max_rows = max(1, MAX_POINTS // len(fields))
    start, cursor = pd.Timestamp(start), pd.Timestamp(end)
    parts = []
    while True:
        df = None
        for attempt in range(3):
            try:
                df = ek.get_timeseries([ric], fields=fields, start_date=start.strftime("%Y-%m-%d"),
                                       end_date=cursor.strftime("%Y-%m-%d"), interval="daily")
                break
            except Exception as e:                       # noqa: BLE001
                if _no_data(e):
                    break
                if attempt == 2:
                    raise RuntimeError(f"..{cursor.date()}: {e}") from e
                time.sleep(attempt + 1)
        if df is None or len(df) == 0:
            break
        df = df.copy()
        df.columns = [str(c).upper() for c in df.columns]
        for f in fields:
            if f not in df.columns:
                df[f] = float("nan")
        df = df[fields]
        if df.dropna(how="all").empty:
            break
        parts.append(df)
        earliest = df.index.min()
        if earliest <= start or len(df) < max_rows:     # the start, or no older history
            break
        cursor = earliest - pd.Timedelta(days=1)
    if not parts:
        return pd.DataFrame(columns=fields, dtype="float64")
    full = pd.concat(parts)
    full = full[~full.index.duplicated(keep="first")].sort_index()
    full.index.name = "Date"
    return full


def fetch_fx(ric, start, end):
    """Daily closes of a currency cross (e.g. EURGBP=, units of the currency per euro), paging backwards."""
    parts, cursor = [], pd.Timestamp(end)
    while True:
        df = ek.get_timeseries(ric, fields="CLOSE", start_date=start, end_date=cursor.strftime("%Y-%m-%d"),
                               interval="daily")
        if df is None or len(df) == 0:
            break
        s = df["CLOSE"].dropna()
        parts.append(s)
        if len(s) < 2900 or s.index.min() <= pd.Timestamp(start):
            break
        cursor = s.index.min() - pd.Timedelta(days=1)
    if not parts:
        return pd.Series(dtype="float64")
    out = pd.concat(parts)
    return out[~out.index.duplicated()].sort_index()


def check_return_scale(panel, label=""):
    """
    Warns if the median |daily return| is outside [0.001, 0.1], the sign of a field in
    percent stored as a fraction (or the opposite). Returns (median, plausible).
    """
    vals = pd.Series(panel.to_numpy().ravel()).dropna().abs()
    vals = vals[vals > 0]
    if not len(vals):
        return float("nan"), False
    med = float(vals.median())
    ok = 0.001 <= med <= 0.1
    if not ok:
        print(f"  WARNING {label}: median |daily return| = {med:.2e}, outside [1e-3, 1e-1]. Check "
              f"RETURN_IN_PERCENT ({RETURN_IN_PERCENT}) and the field {TOTAL_RETURN_FIELD}.")
    return med, ok


# ── Cache per RIC ─────────────────────────────────────────────────────────────────────
# Each RIC is stored in <parts_dir>/<RIC>__<YYYYMMDD>_<YYYYMMDD>.csv, with its range in the
# name, so that the cache knows whether it covers a range; <RIC>.csv (no range) covers the
# whole sample. What is read from the cache is always cut to the requested range.

def safe_name(ric):
    """RIC -> safe file name (the '^' of delisted RICs becomes '_')."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", ric)


def cached_part(parts_dir, ric, lo, hi):
    """Path of a cached file of `ric` that covers [lo, hi], or None."""
    safe = safe_name(ric)
    whole = os.path.join(parts_dir, safe + ".csv")
    if os.path.exists(whole):
        return whole
    lo_s, hi_s = f"{lo:%Y%m%d}", f"{hi:%Y%m%d}"
    for path in glob.glob(os.path.join(parts_dir, safe + "__*.csv")):
        span = os.path.basename(path)[len(safe) + 2:-4].split("_")
        if len(span) == 2 and span[0] <= lo_s and span[1] >= hi_s:
            return path
    return None


def _delete_parts(parts_dir, ric):
    safe = safe_name(ric)
    for path in [os.path.join(parts_dir, safe + ".csv"), *glob.glob(os.path.join(parts_dir, safe + "__*.csv"))]:
        if os.path.exists(path):
            os.remove(path)


def download_with_cache(tasks, parts_dir, fetch, force=False, label=""):
    """
    Resumable download loop. `tasks` = [(ric, lo, hi), ...] and `fetch(ric, lo, hi)`
    returns a Series or DataFrame indexed by date. Whatever `fetch` returns is cached, also
    if empty (RICs without data are not requested again); a network or quota error is not
    cached, and the RIC is requested again on the next run.

    Returns {ric: DataFrame cut to [lo, hi]} of the RICs with data, in the order of `tasks`.
    """
    os.makedirs(parts_dir, exist_ok=True)
    t0 = time.time()
    ok = empty = cached = errors = 0
    paths = {}
    for i, (ric, lo, hi) in enumerate(tasks, 1):
        path = None if force else cached_part(parts_dir, ric, lo, hi)
        if path is not None:
            cached += 1
            paths[ric] = path
            continue
        try:
            data = fetch(ric, lo, hi)
        except Exception as e:                           # noqa: BLE001
            print(f"  [{label}] [{i}/{len(tasks)}] {ric}: ERROR {e}")
            errors += 1
            continue
        _delete_parts(parts_dir, ric)
        path = os.path.join(parts_dir, f"{safe_name(ric)}__{lo:%Y%m%d}_{hi:%Y%m%d}.csv")
        (data.to_frame(ric) if isinstance(data, pd.Series) else data).to_csv(path)
        paths[ric] = path
        ok, empty = (ok + 1, empty) if len(data) else (ok, empty + 1)
        if (ok + empty) % 25 == 0:
            print(f"  [{label}] [{i}/{len(tasks)}] ok={ok} empty={empty} cached={cached} errors={errors} "
                  f"({time.time() - t0:.0f} s)")
    print(f"  [{label}] {len(tasks)} RICs: ok={ok} empty={empty} cached={cached} errors={errors} "
          f"({time.time() - t0:.0f} s)")
    if errors:
        print(f"  [{label}] {errors} RICs failed (network or quota) and are not in the panel: run the "
              f"same command again to complete them (the cache keeps the rest).")
    out = {}
    for ric, lo, hi in tasks:
        if ric not in paths:
            continue
        df = pd.read_csv(paths[ric], index_col=0, parse_dates=True)
        if len(df):
            df = df.loc[(df.index >= lo) & (df.index <= hi)]
        if len(df):
            out[ric] = df
    return out
