#!/usr/bin/env python3
"""Is the anytime-TD model calibrated? Walk-forward check on past seasons.

    python scripts/td_model_check.py --seasons 2023 2024 2025

Downloads play-by-play for the test seasons plus two earlier seasons (once, cached). For
each test season it fits league TD rates on earlier seasons, predicts every player-game from
pre-game opportunity shares and closing-line team totals, and compares with what happened.
Good calibration = predicted and actual columns match in every bin.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.td_model import calibrate, load_opportunities  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--games")
    ap.add_argument("--opps", help="local opportunities csv (testing)")
    args = ap.parse_args()
    games = load_games(args.games)
    lo = min(args.seasons) - 2
    opps = pd.read_csv(args.opps) if args.opps else load_opportunities(range(lo, max(args.seasons) + 1))
    summary, calib = calibrate(games, opps, args.seasons)
    pd.set_option("display.width", 200)
    print("\n=== Anytime-TD model, out of sample ===")
    print(summary.round(4).to_string(index=False))
    c = calib.copy()
    c["predicted"] = (c["predicted"] * 100).round(1)
    c["actual"] = (c["actual"] * 100).round(1)
    print("\nCalibration (percent):")
    print(c.to_string(index=False))
    calib.to_csv(config.OUTPUT_DIR / "td_model_calibration.csv", index=False)
    print("\nBrier/log loss below baseline = the model separates scorers from non-scorers.")


if __name__ == "__main__":
    main()
