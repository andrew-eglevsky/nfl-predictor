"""Track record of what the site suggests, from the 2010-2026 backtest at closing prices (games.csv).
Rebuilt with scripts/track_record.py.

BOOSTED: one parlay a week from moneyline and spread legs, 3+ legs, 30% profit boost, picked by
    edges.best_parlays (best expected profit for its risk), 1u each:
    (units per season, seasons up, units per season the odds predicted, worst season, hit rate,
     bankroll after 17 seasons at the site's stakes starting from 100u).
TEASER: the spread parlay (two underdogs of +1.5 to +2.5 teased 6 points at -120):
    (units per season, seasons up, return per bet).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parent.parent / "assets" / "track_record.csv"
FIRST, LAST, SEASONS = 2010, 2026, 17
BOOSTED = (3.1, 12, 2.1, -6.7, 0.48, 268)
TEASER = (1.9, 13, 0.127)
BOTH = (5.0, 13)                             # units per season, seasons up
NO_BOOST_ROI = -0.03                         # parlays at normal prices (fair chances from the Vegas line)
TD_BOOST_NEEDED = 0.35                       # TD parlays at modeled 2026 prices needed about this boost to pay off

COLUMNS = {"boosted": "Boosted parlay", "teaser": "Spread parlay", "both": "Both"}


def table() -> pd.DataFrame:
    """Units won or lost each season (2026 is a partial season)."""
    return pd.read_csv(PATH)
