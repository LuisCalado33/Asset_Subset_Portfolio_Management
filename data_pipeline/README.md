# Data pipeline

How the panels of the paper are built: download from Refinitiv/LSEG Eikon and cleaning.
The data are licensed and are not distributed with the repository; this code rebuilds them
for anyone with an Eikon (Workspace) license. Without one, use your own data in the same
format (see the end of this page) or the synthetic panels of `synthetic.py`.

Markets: `us` (S&P 500), `japan` (Nikkei 225), `canada` (S&P/TSX Composite) and `europe`
(STOXX Europe 600, converted to EUR), daily from January 2001 to December 2025. Australia
is left out: Eikon has no historical composition of any index of the ASX.

## Requirements

- A Workspace/Eikon desktop session open and logged in (the API is local).
- `pip install -r requirements-eikon.txt` (the `eikon` package).
- Your app key (App Key Generator of Workspace) in the environment variable
  `EIKON_APP_KEY`. Never write it in the code.

## Steps

From the root of the repository:

```bash
# 1. Point-in-time universe: composition of each index, total returns and prices (raw)
python -m data_pipeline.download --universe pit
# 2. Exchange rates against the euro (for Europe)
python -m data_pipeline.download_fx
# 3. Cleaning -> data/pit/<market>/returns.csv and membership.csv
python -m data_pipeline.clean --universe pit

# Biased universe (the paper uses it in the US only): current members with a complete history
python -m data_pipeline.download --universe biased --market us --as_of 2025-12-31
python -m data_pipeline.clean --universe biased --market us
```

The download is resumable: every series is cached in `data/raw/`, and running the same
command again only requests what is missing (Eikon has a daily quota).
`--max_rics 8` makes a quick test, `--composition_only` stops after the composition, and
`--offline` rebuilds the composition (or the biased panels) from the cache without Eikon.
Eikon revises its data and its logs of index changes over time, so a new download may
differ slightly from the one of the paper (made in September and October 2026).

| Module | What it does |
|---|---|
| `markets.py` | The indices: Eikon chain, index RIC, expected size, foreign exchanges, currency. Add an entry to add an index. |
| `eikon_api.py` | Connection, requests to Eikon (index changes, total return, prices, exchange rates) and the cache. |
| `composition.py` | Daily point-in-time composition from the log of joiners and leavers, with the corrections of `corrections/` and the entry rule. |
| `download.py` | Download of the raw panels of each universe. |
| `download_fx.py` | Exchange rates against the euro. |
| `cleaning.py` | The cleaning rules, the same for both universes. |
| `clean.py` | Cleaning of each universe into the panels the model reads, and selection of the complete histories in the biased one. |
| `synthetic.py` | Synthetic panels in the same format, to try the code without data. |

## The point-in-time universe

An asset is eligible for the portfolio formed on day t if it was a member of the index at
the close of t−1 and its returns over the 252 previous sessions are complete; the rule is
applied by the model (`portfolio/data.py`), not here. The direct snapshots of a
composition in Eikon only have recent history, so the daily composition is rebuilt from
the log of joiners and leavers of each index, backwards from today's constituents and
forwards from the first snapshot of the log; a company is a member on the days on which
both reconstructions agree (the entry rule, see `composition.py`). Eight changes missing
from the Eikon log are added from external sources (`corrections/added_events.csv`). Every
asset that was ever a member is downloaded, including those delisted later (bankruptcies,
mergers, removals), from 14 months before its first day as a member to a year after its last.

## Cleaning

Only rules, without case-by-case fixes, in this order (details in `cleaning.py`):

0. A return ≤ −100 % or not finite stops the cleaning.
1. Lines listed outside the market (US and Johannesburg lines in Canada and Europe) are dropped.
2. A series that belongs to another instrument is replaced by the return of its adjusted price.
3. Corporate actions booked twice (|r| ≥ 30 % that the adjusted price does not back) take the price return.
4. Sessions the total return skips (holidays of one exchange with the market open) are added and filled with the price return.
5. Dates on which fewer than half of the live assets trade are removed (their returns are compounded into the next observation).
6. Runs of 10 or more sessions without trading are suspensions and become NaN.
7. Shorter gaps become 0.
8. A membership period that duplicates another member is removed.
9. Europe is converted to EUR (unhedged).

In the biased universe the same cleaning is applied to the current members of each index
(on 31 December 2025), and those with returns over the whole sample and no gap left by the
cleaning are kept (`clean.py`): a fixed universe, with 347 assets in the US.

### Known limitations of the data

- Some members of the indices have no returns in Eikon (0.4 % of the eligible
  asset-sessions); most of them are alive or were acquired.
- 22 members that went bankrupt or were rescued (Lehman, SVB, Anglo Irish, Banco Popular…)
  have series that end before their final fall: a portfolio holding them sells at the last
  price.
- A stock suspended during a holding period is sold at its last price at the next
  rebalance if it is still suspended.
- A few corporate actions are wrong in both the total return and the price, so no rule can
  see them (e.g. IFIL +310 % when merging with Exor); they are left as they are.
- Steps 6 and 7 look slightly ahead: whether a run without trading is a suspension depends
  on its length.

## Output format (also for your own data)

The model reads one folder per universe with one subfolder per market (`portfolio/data.py`):

```
data/<universe>/
├── panel_info.json            (optional) description of the panels
└── <market>/
    ├── returns.csv            daily total returns as fractions: first column Date, one column per asset,
    │                          NaN where the asset has no data (before listing, after delisting, suspended)
    └── membership.csv         index membership: one row per effective date of a change (first column Date),
                               one column per asset, 1 if a member from that date until the next row; an
                               asset missing from the file is never a member; a single row = a fixed universe
```

Any source that produces these two files can be used with the rest of the repository
(`train_portfolio.py --data_dir data/<universe>`). The walk-forward blocks are anchored to
the first session of the market `us` (or of the first market if there is none) and test
the calendar years 2006-2025 (`portfolio/config.py`); adjust `FIRST_TEST_OFFSET` and
`N_BLOCKS` there for other periods.
