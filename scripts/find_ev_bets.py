#!/usr/bin/env python3
"""Find positive-expected-value NFL bets across sportsbooks right now.

    export ODDS_API_KEY=your_key            # free key: https://the-odds-api.com
    python scripts/find_ev_bets.py --bankroll 1000 --books draftkings,fanduel,betmgm
    python scripts/find_ev_bets.py --snapshot data/odds/odds_20261210_1800.json   # re-run offline

How it prices: de-vigs the sharpest books available (Pinnacle/Circa when your regions
include them, e.g. --regions us,eu) or the cross-book median, converts every line into an
implied expected margin/total with a key-number-aware distribution, then prices each side at
each book. Optional --model-weight blends in this project's own projection (from
scripts/predict_week.py output); 0 = pure market, which the backtest favors.

Output: output/ev_bets_<time>.csv (the bets) and output/ev_all_<time>.csv (every price).
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.ev import evaluate, fair_values, implied_means, pick_bets  # noqa: E402
from nflpred.margins import fit_margin_model, load_model, save_model  # noqa: E402
from nflpred.odds import DEFAULT_SHARP_BOOKS, fetch_odds, flatten, load_snapshot, two_way  # noqa: E402


def margin_model(args):
    path = config.DATA_DIR / "margin_model.json"
    if path.exists() and not args.refit:
        return load_model(path)
    games = load_games(args.games)
    m = fit_margin_model(games)
    save_model(m, path)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=os.environ.get("ODDS_API_KEY"))
    ap.add_argument("--regions", default="us,eu", help="eu adds Pinnacle as a sharp reference; cost = markets x regions")
    ap.add_argument("--markets", default="h2h,spreads,totals")
    ap.add_argument("--snapshot", help="use a saved odds JSON instead of calling the API")
    ap.add_argument("--books", help="comma list of books you can bet at (default: all)")
    ap.add_argument("--sharp", default=",".join(DEFAULT_SHARP_BOOKS))
    ap.add_argument("--bankroll", type=float, default=1000)
    ap.add_argument("--min-ev", type=float, default=0.02, help="minimum EV per unit (0.02 = 2%%)")
    ap.add_argument("--kelly", type=float, default=0.25, help="fraction of full Kelly")
    ap.add_argument("--max-bet", type=float, default=0.02, help="max stake as share of bankroll")
    ap.add_argument("--model-weight", type=float, default=0.0)
    ap.add_argument("--picks", help="picks CSV from predict_week.py for --model-weight")
    ap.add_argument("--devig", default="power", choices=["power", "multiplicative"])
    ap.add_argument("--games", help="local games.csv (to fit the margin distribution)")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()

    if args.snapshot:
        events = load_snapshot(args.snapshot)
    else:
        if not args.api_key:
            sys.exit("Set ODDS_API_KEY (free key at https://the-odds-api.com) or pass --snapshot.")
        events, usage = fetch_odds(args.api_key, args.regions, args.markets)
        print(f"Odds API credits remaining: {usage.get('x-requests-remaining')} "
              f"(this call used {usage.get('x-requests-last')})")

    flat = flatten(events)
    if flat.empty:
        sys.exit("No odds returned.")
    now = pd.Timestamp(datetime.now(timezone.utc))
    if not args.snapshot:
        flat = flat[flat["commence_time"] > now]  # pre-game only
    tw = two_way(flat)
    mm = margin_model(args)
    tw = implied_means(tw, mm, args.devig)
    sharp = [b.strip() for b in args.sharp.split(",") if b.strip()]
    fair = fair_values(tw, sharp)

    model = None
    if args.model_weight > 0:
        if not args.picks:
            sys.exit("--model-weight needs --picks output/picks_<season>_wk<NN>.csv")
        p = pd.read_csv(args.picks)
        model = pd.DataFrame({"home": p["home"], "away": p["away"],
                              "model_margin": p["stats_margin"], "model_total": p["total"]})

    cands = evaluate(tw, fair, mm, model, args.model_weight)
    books = [b.strip() for b in args.books.split(",")] if args.books else None
    bets = pick_bets(cands, args.bankroll, args.min_ev, args.kelly, args.max_bet, books)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    cands.to_csv(out / f"ev_all_{stamp}.csv", index=False)
    cols = ["commence_time", "away", "home", "market", "selection", "book", "american",
            "fair_american", "p_win", "p_push", "ev", "stake", "source"]
    bets[cols].to_csv(out / f"ev_bets_{stamp}.csv", index=False)

    src = fair.groupby("source").size().to_dict()
    print(f"\n{len(tw['event_id'].unique())} games, {tw['book'].nunique()} books; fair price from: {src}")
    if bets.empty:
        print(f"No bets with EV >= {args.min_ev:.1%}. That's normal: real edges are rare.")
        return
    show = bets[cols].copy()
    show["commence_time"] = show["commence_time"].dt.tz_convert("America/New_York").dt.strftime("%a %H:%M")
    for c in ("p_win", "p_push", "ev"):
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    pd.set_option("display.width", 220)
    print(show.to_string(index=False))
    print(f"\nTotal stake ${bets['stake'].sum():,.0f} of ${args.bankroll:,.0f} bankroll "
          f"({args.kelly:g} Kelly, max {args.max_bet:.0%} per bet).")
    print("Prices move fast: confirm the odds at the book before betting. Log placed bets in bets.csv.")


if __name__ == "__main__":
    main()
