"""
The markets of the paper: one stock index each, with the fields the data pipeline needs.
To add an index, add an entry to MARKETS (and, if it converts currency, the exchanges of
its RICs to CURRENCY_BY_SUFFIX).

    chain              Eikon chain of the current constituents: the anchor of the
                       reconstruction of the historical composition
    index              RIC of the index: the one its log of joiners and leavers is requested on
    expected_size      (min, max) number of members on any date, only to warn when the
                       reconstruction looks truncated
    foreign_suffixes   exchanges of lines listed outside the market (another currency and
                       calendar), dropped by the cleaning (step 1)
    currency           currency the returns are converted to (None: local currency)

Australia is not here: Eikon has no historical composition for any index of the ASX.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MarketSpec:
    chain: str
    index: str
    expected_size: tuple
    foreign_suffixes: frozenset = field(default_factory=frozenset)
    currency: str = None


MARKETS = {
    "us":     MarketSpec("0#.SPX", ".SPX", (495, 510)),                   # S&P 500 (some firms with two classes)
    "japan":  MarketSpec("0#.N225", ".N225", (220, 230)),                 # Nikkei 225
    "canada": MarketSpec("0#.GSPTSE", ".GSPTSE", (180, 320),              # S&P/TSX Composite (TSE 300 until 2002)
                         foreign_suffixes=frozenset({"N", "OQ", "O", "A"})),
    "europe": MarketSpec("0#.STOXX", ".STOXX", (590, 610),                # STOXX Europe 600
                         foreign_suffixes=frozenset({"N", "OQ", "O", "A", "J"}), currency="EUR"),
}

# Currency of each exchange (suffix of the RIC), for the markets converted to one currency.
# A RIC of an exchange missing here stops the conversion with an error.
BASE_CURRENCY = "EUR"
CURRENCY_BY_SUFFIX = {
    "L": "GBP",                                      # London (quoted in pence; the factor cancels in returns)
    "S": "CHF", "SW": "CHF", "VX": "CHF",            # SIX Swiss / virt-x
    "ST": "SEK",                                     # Stockholm
    "CO": "DKK",                                     # Copenhagen
    "OL": "NOK",                                     # Oslo
    "WA": "PLN",                                     # Warsaw
    "IC": "ISK",                                     # Reykjavik
    "PR": "CZK",                                     # Prague
    "DE": "EUR", "F": "EUR",                         # Xetra / Frankfurt
    "PA": "EUR", "AS": "EUR", "MI": "EUR",           # Paris / Amsterdam / Milan
    "MC": "EUR", "BR": "EUR", "VI": "EUR",           # Madrid / Brussels / Vienna
    "HE": "EUR", "LS": "EUR", "I": "EUR", "IR": "EUR",  # Helsinki / Lisbon / Dublin
    "AT": "EUR", "LU": "EUR",                        # Athens / Luxembourg
}


def exchange_suffix(ric):
    """RIC -> exchange suffix ('VOD.L' -> 'L'). Delisted RICs carry '^<month><year>' after the suffix ('VOD.L^A05')."""
    return str(ric).split("^", 1)[0].rsplit(".", 1)[-1]
