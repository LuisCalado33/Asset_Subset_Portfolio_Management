"""
Daily exchange rates against the euro, for the markets converted to one currency (Europe,
step 9 of cleaning.py). The RICs EURxxx= give units of the currency per euro (EURGBP= ~0.85);
the currencies are those of markets.CURRENCY_BY_SUFFIX other than the euro.

Output: <data_root>/raw/fx_eur.csv (Date + one column per currency), with the gaps as they
come: the cleaning carries them to the calendar of the panel.

Usage:
    python -m data_pipeline.download_fx

Needs Workspace/Eikon open and EIKON_APP_KEY set (see eikon_api.py).
"""
import argparse
import os
import sys

import pandas as pd

from . import eikon_api as api
from .markets import BASE_CURRENCY, CURRENCY_BY_SUFFIX

START, END = "2000-01-01", api.END_DATE      # before the start of any panel, with a margin


def main():
    p = argparse.ArgumentParser(description="Daily exchange rates against the euro.")
    p.add_argument("--data_root", default="data", help="Root of the data folder (default data).")
    a = p.parse_args()
    api.connect()
    rics = {c: f"{BASE_CURRENCY}{c}=" for c in sorted(set(CURRENCY_BY_SUFFIX.values()) - {BASE_CURRENCY})}
    series = {}
    for currency, ric in rics.items():
        s = api.fetch_fx(ric, START, END)
        print(f"[{currency}] {ric}: " + (f"{len(s)} days {s.index.min().date()}..{s.index.max().date()}"
                                         if len(s) else "NO DATA"))
        if len(s):
            series[currency] = s
    if len(series) != len(rics):
        sys.exit(f"Missing currencies: {sorted(set(rics) - set(series))}. Nothing written: converting with "
                 f"some of them would leave part of the panel unconverted.")
    fx = pd.concat(series, axis=1).sort_index()
    fx.index.name = "Date"
    path = os.path.join(a.data_root, "raw", "fx_eur.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fx.to_csv(path, float_format="%.10g")
    print(f"-> {path} ({fx.shape[0]} days × {fx.shape[1]} currencies)")


if __name__ == "__main__":
    main()
