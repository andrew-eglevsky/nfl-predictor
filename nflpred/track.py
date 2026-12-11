"""Track record of the site's parlays, from the 2010-2026 backtest (one parlay a week, 1 unit each, at the
closing moneylines; each season predicted using only earlier seasons). Rebuilt with scripts/track_record.py.

NO_BOOST[source][risk level] = (units per season, seasons up), the site's "Most likely to hit" parlays.
BOOST30[risk level] = (units per season, seasons up, units per season the odds predicted, worst season),
    "Best value" parlays of 3+ legs with a 30% profit boost, fair chances from the Vegas line.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parent.parent / "assets" / "track_record.csv"
FIRST, LAST, SEASONS = 2010, 2026, 17
NO_BOOST = {"model": {"Balanced": (-1.2, 5), "Long Shot": (-0.9, 7), "Safer": (-2.0, 5)}, "blend": {"Balanced": (-0.4, 8), "Long Shot": (0.0, 6), "Safer": (-1.4, 5)}, "market": {"Balanced": (-1.7, 7), "Long Shot": (1.3, 9), "Safer": (-1.5, 6)}}
BOOST30 = {"Balanced": (6.0, 12, 2.8, -12.0), "Long Shot": (8.6, 11, 3.4, -20.0), "Safer": (2.7, 13, 1.5, -8.4)}
ROI_ALL = {"blend": -0.03, "market": -0.031, "model": -0.07}          # every no-boost parlay, by source
TEASER = (1.6, 13, 0.105)   # units per season, seasons up, return per bet
TD_BOOST_NEEDED = 0.35                       # TD parlays at modeled 2026 prices needed about this boost to pay off

COLUMNS = {"nb_model": "Your model", "nb_blend": "Your model + Vegas line", "nb_market": "Vegas",
           "boost_safer": "Safer", "boost_bal": "Balanced", "boost_long": "Long Shot", "teaser": "Underdog +6 parlay"}


def table() -> pd.DataFrame:
    """Units won or lost each season (2026 is a partial season)."""
    return pd.read_csv(PATH)
