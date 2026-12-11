#!/usr/bin/env python3
"""Weekly picks: winner, win probability, projected margin/total and score for every game.

    python scripts/predict_week.py                     # next unplayed week, fresh data
    python scripts/predict_week.py --season 2026 --week 15
    python scripts/predict_week.py --pbp               # include EPA features (slower first run)
    python scripts/predict_week.py --qb "KC=Carson Wentz" --qb "BUF=00-0034857"

--qb overrides the starting QB for a team (use when a starter is ruled out): give a QB name
or GSIS id. A QB never seen before is treated as a no-history backup.

Recommended pick = `blend_w` (market-anchored blend: highest backtested accuracy).
`stats_lr` is the independent (no betting line) opinion; its disagreement with the market
is shown as `edge` (model margin minus market spread, home perspective).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games, load_team_games  # noqa: E402
from nflpred.weekly import elo_params, next_week, weekly_picks  # noqa: E402


def parse_qb_overrides(items, games):
    """'KC=Patrick Mahomes' -> {'KC': <gsis id or name>}"""
    from nflpred.teams import franchise
    name_to_id = {}
    for side in ("home", "away"):
        if f"{side}_qb_name" in games and f"{side}_qb_id" in games:
            sub = games[[f"{side}_qb_name", f"{side}_qb_id"]].dropna()
            name_to_id.update(dict(zip(sub.iloc[:, 0].str.lower(), sub.iloc[:, 1])))
    out = {}
    for it in items or []:
        team, qb = it.split("=", 1)
        out[franchise(team.strip().upper())] = name_to_id.get(qb.strip().lower(), qb.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--games", help="local games.csv instead of downloading")
    ap.add_argument("--team-games", help="local team-game EPA csv")
    ap.add_argument("--pbp", action="store_true", help="use play-by-play EPA features")
    ap.add_argument("--no-refresh", action="store_true", help="use cached data as-is")
    ap.add_argument("--qb", action="append", help="TEAM=QB override (repeatable)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cache = config.DATA_DIR / "games.csv"
    stale = (not cache.exists()) or (time.time() - cache.stat().st_mtime > 6 * 3600)
    games = load_games(args.games, refresh=(not args.games and not args.no_refresh and stale))

    if args.season is None or args.week is None:
        nw = next_week(games)
        if nw is None:
            sys.exit("No unplayed games in the data. Pass --season and --week.")
        args.season = args.season or nw[0]
        args.week = args.week or nw[1]

    team_games = None
    if args.team_games:
        team_games = pd.read_csv(args.team_games)
    elif args.pbp:
        seasons = sorted(games.loc[games["played"], "season"].unique())
        # always refresh the current season's play-by-play
        team_games = pd.concat([load_team_games(seasons[:-1]),
                                load_team_games(seasons[-1:], refresh=not args.no_refresh)])

    params = elo_params(games, out)   # tuned once by run_backtest.py (same --out), else now
    overrides = parse_qb_overrides(args.qb, games)
    try:
        res, n_train = weekly_picks(games, args.season, args.week, team_games, overrides, params)
    except ValueError as e:
        sys.exit(str(e))
    res["kickoff"] = res["kickoff"].dt.strftime("%a %m/%d %H:%M")
    path = out / f"picks_{args.season}_wk{args.week:02d}.csv"
    res.to_csv(path, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = ["kickoff", "away", "home", "pick", "win_prob", "confidence", "score", "home_margin", "total",
            "mkt_spread", "mkt_total", "edge", "actual"]
    print(f"\n{args.season} week {args.week}  (model: blend_w; trained on {n_train} games)\n")
    print(res[show].to_string(index=False))
    print("\nhome_margin/mkt_spread: + means home favored. edge = stats model margin - market spread.")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
