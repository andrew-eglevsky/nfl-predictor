#!/usr/bin/env python3
"""Anytime-touchdown scorer bets with positive expected value.

    export ODDS_API_KEY=your_key
    python scripts/td_props.py --books draftkings,fanduel --bankroll 500
    python scripts/td_props.py --model --model-weight 0.3      # blend in the nflverse TD model
    python scripts/td_props.py --snapshot data/odds/props_20261212_1500.json   # re-run offline, 0 credits

Credits: listing games is free; props cost about 1 credit per game per region per market
(~16 credits for a full Sunday slate in region 'us'). The script shows the estimate and stops
if it exceeds --max-credits.

Fair price = leave-one-out median across books (see nflpred/props.py). With --model, the
nflverse model (nflpred/td_model.py) is shown beside it and can be blended in; it needs
play-by-play for recent seasons (downloaded once, ~25 MB per season).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.props import (consensus_fair, evaluate_props, fetch_event_props, fetch_events,  # noqa: E402
                           flatten_props, pick_props, save_snapshot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=os.environ.get("ODDS_API_KEY"))
    ap.add_argument("--snapshot", help="saved props JSON (no API call)")
    ap.add_argument("--markets", default="player_anytime_td")
    ap.add_argument("--regions", default="us")
    ap.add_argument("--days", type=int, default=7, help="games starting within this many days")
    ap.add_argument("--max-credits", type=int, default=40)
    ap.add_argument("--books", help="comma list of books you can bet at")
    ap.add_argument("--bankroll", type=float, default=500)
    ap.add_argument("--min-ev", type=float, default=0.05)
    ap.add_argument("--kelly", type=float, default=0.25)
    ap.add_argument("--max-bet", type=float, default=0.01)
    ap.add_argument("--hold", type=float, help="assumed margin on Yes-only prices (default: measured or 12%%)")
    ap.add_argument("--min-books", type=int, default=3)
    ap.add_argument("--max-odds", type=int, default=600, help="ignore prices longer than this (American)")
    ap.add_argument("--no-agree", action="store_true",
                    help="with --model, also list bets the model doesn't back (default: require agreement)")
    ap.add_argument("--model", action="store_true", help="add the nflverse TD model")
    ap.add_argument("--model-weight", type=float, default=0.0)
    ap.add_argument("--games", help="local games.csv for the model")
    ap.add_argument("--no-refresh", action="store_true", help="don't re-download this season's play-by-play")
    ap.add_argument("--opps", help="local td opportunities csv for the model (testing)")
    ap.add_argument("--roster", help="local roster csv for the model (testing)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()

    if args.snapshot:
        event_odds = json.loads(Path(args.snapshot).read_text())
    else:
        if not args.api_key:
            sys.exit("Set ODDS_API_KEY or pass --snapshot.")
        events = fetch_events(args.api_key, args.days)
        n_mk = len(args.markets.split(","))
        n_rg = len(args.regions.split(","))
        est = len(events) * n_mk * n_rg
        print(f"{len(events)} games in the next {args.days} days; props will cost up to ~{est} credits.")
        if est > args.max_credits:
            sys.exit(f"Above --max-credits {args.max_credits}. Use --days 3 or raise --max-credits.")
        event_odds, usage = [], {}
        for ev in events:
            try:
                body, usage = fetch_event_props(args.api_key, ev["id"], args.markets, args.regions)
                event_odds.append(body)
            except Exception as e:  # pragma: no cover - network
                print(f"  skipped {ev.get('away_team')} at {ev.get('home_team')}: {e}")
        snap = save_snapshot(event_odds)
        print(f"credits remaining: {usage.get('x-requests-remaining')}; snapshot -> {snap}")

    wide = flatten_props(event_odds)
    if wide.empty:
        sys.exit("No props returned (books may not have posted them yet; they usually appear midweek).")
    w, hold = consensus_fair(wide, args.hold, args.min_books)

    model = None
    if args.model:
        from nflpred.data import load_games
        from nflpred.td_model import load_opportunities, load_roster, upcoming_probs
        games = load_games(args.games)
        season = int(games.loc[~games["played"], "season"].min()) if (~games["played"]).any() else int(games["season"].max())
        if args.opps:
            opps = pd.read_csv(args.opps)
        else:  # earlier seasons from cache; the current season re-downloaded for the latest week
            opps = pd.concat([load_opportunities(range(season - 2, season)),
                              load_opportunities([season], refresh=not args.no_refresh)], ignore_index=True)
        roster = pd.read_csv(args.roster) if args.roster else load_roster(season)
        model = upcoming_probs(games, opps, roster)
        model.to_csv(Path(args.out) / "td_model_upcoming.csv", index=False)

    cands = evaluate_props(w, model, args.model_weight)
    books = [b.strip() for b in args.books.split(",")] if args.books else None
    max_price = 1 + args.max_odds / 100.0
    bets = pick_props(cands, args.bankroll, args.min_ev, args.kelly, args.max_bet, books,
                      max_price=max_price, require_agree=bool(args.model and not args.no_agree))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    cands.to_csv(out / f"td_all_{stamp}.csv", index=False)
    cols = ["commence_time", "away", "home", "player", "side", "book", "american", "fair_american",
            "p_win", "p_model", "ev", "stake", "n_books", "fair_source"]
    bets[[c for c in cols if c in bets]].to_csv(out / f"td_bets_{stamp}.csv", index=False)

    print(f"\n{wide['player'].nunique()} players, {wide['book'].nunique()} books; "
          f"assumed hold on Yes-only prices: {hold:.1%} (shaded harder on long shots); max odds +{args.max_odds}")
    if model is not None and len(model):
        print(f"TD model: {len(model)} players priced; calibration c={model['calibration_c'].iloc[0]:.2f}, gamma={model['calibration_gamma'].iloc[0]:.2f}")
    if bets.empty:
        print(f"No TD props with EV >= {args.min_ev:.0%} against the cross-book consensus.")
        return
    show = bets[[c for c in cols if c in bets]].copy()
    show["commence_time"] = show["commence_time"].dt.tz_convert("America/New_York").dt.strftime("%a %H:%M")
    for c in ("p_win", "p_model", "ev"):
        if c in show:
            show[c] = show[c].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.1f}%")
    pd.set_option("display.width", 220)
    print(show.to_string(index=False))
    print(f"\nTotal stake ${bets['stake'].sum():,.0f}. TD props are high-variance: most of these lose; "
          "the edge only shows over many bets. Confirm prices at the book.")


if __name__ == "__main__":
    main()
