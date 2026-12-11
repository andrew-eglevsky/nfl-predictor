"""Paths, data URLs and default parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

# nflverse sources (public, updated during the season)
GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{season}.csv.gz"
)

FIRST_SEASON = 1999          # first season with nflverse play-by-play + lines
FIRST_PBP_SEASON = 1999

# Standard deviation of (actual home margin - expected home margin).
# Stern (1991) estimated 13.86; more recent estimates ~13.5. Re-estimated from
# training data inside the backtest; this is only the fallback.
MARGIN_SD = 13.5
TOTAL_SD = 13.5

# Elo defaults (538-style). Tuned values from scripts/tune_elo.py override these.
ELO_DEFAULTS = dict(
    k=20.0,            # update speed
    hfa=48.0,          # home-field advantage in Elo points (~1.9 pts; HFA has shrunk)
    revert=1 / 3,      # fraction regressed to the mean between seasons
    mean=1505.0,
    elo_per_point=25.0,  # Elo difference / 25 = point spread
    rest_bye=25.0,       # Elo bonus for coming off a bye (~1 pt)
    qb_share=0.0,        # 0 disables QB-Elo; ~0.2-0.4 typical when enabled
    qb_new_prior=-40.0,  # Elo rating (relative) of a QB with no NFL starts
    qb_revert=0.25,
    playoff_mult=1.0,
)
