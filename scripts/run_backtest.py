#!/usr/bin/env python3
"""Run the full walk-forward backtest.

    python scripts/run_backtest.py                      # downloads nflverse games.csv
    python scripts/run_backtest.py --pbp                # + EPA features from play-by-play
    python scripts/run_backtest.py --games path/to/games.csv --team-games path/to/team_games.csv

Outputs (output/ or --out):
    backtest_summary.csv   one row per model: accuracy, Brier, log loss, margin/total/score MAE, ATS
    per_season_accuracy.csv
    calibration.csv
    predictions.csv        every game x model (probability, margin, total, expected + realistic score)
    params.json            tuned Elo / QB-Elo parameters
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.backtest import summarize, tune_elo_params, walk_forward  # noqa: E402
from nflpred.data import load_games, load_team_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.models import default_models  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", help="local games.csv (default: download/cached nflverse file)")
    ap.add_argument("--team-games", help="local per-team-game EPA csv (e.g. from --pbp run)")
    ap.add_argument("--pbp", action="store_true", help="download play-by-play for EPA features")
    ap.add_argument("--refresh", action="store_true", help="re-download data")
    ap.add_argument("--first-test", type=int, default=2010)
    ap.add_argument("--last-test", type=int, default=None)
    ap.add_argument("--no-gbm", action="store_true")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    games = load_games(args.games, refresh=args.refresh)
    print(f"games: {len(games)} ({games['season'].min()}-{games['season'].max()}), "
          f"played: {int(games['played'].sum())}")

    team_games = None
    if args.team_games:
        team_games = pd.read_csv(args.team_games)
    elif args.pbp:
        seasons = sorted(games.loc[games["played"], "season"].unique())
        team_games = load_team_games(seasons, refresh=args.refresh)
    if team_games is not None:
        print(f"team-games (EPA): {len(team_games)}")

    print("tuning Elo on 2002-2009 ...")
    elo_p, qb_p = tune_elo_params(games, verbose=True)
    (out / "params.json").write_text(json.dumps({"elo": elo_p, "qbelo": qb_p}, indent=2))

    print("building features ...")
    df = build_features(games, team_games, elo_params=elo_p, qbelo_params=qb_p)

    last = args.last_test or int(games.loc[games["played"], "season"].max())
    print(f"walk-forward {args.first_test}-{last} ...")
    preds = walk_forward(df, default_models(include_gbm=not args.no_gbm),
                         range(args.first_test, last + 1))
    overall, per_season, calib = summarize(preds)

    preds.to_csv(out / "predictions.csv", index=False)
    overall.to_csv(out / "backtest_summary.csv")
    per_season.to_csv(out / "per_season_accuracy.csv")
    calib.to_csv(out / "calibration.csv", index=False)

    pd.set_option("display.width", 200)
    cols = [c for c in ["games", "accuracy", "brier", "log_loss", "margin_mae", "total_mae",
                        "team_pts_mae", "team_pts_mae_realistic", "exact_score_hits", "ats_pct"]
            if c in overall]
    print("\n=== Out-of-sample results (same games for every model) ===")
    print(overall[cols].astype(float).round(4).to_string())
    print("\n=== Straight-up accuracy by season ===")
    print(per_season.round(3).to_string())
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
