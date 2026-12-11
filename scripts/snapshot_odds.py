#!/usr/bin/env python3
"""Save odds snapshots to snapshots/ for the scheduled GitHub job (.github/workflows/odds.yml).

The site keeps odds fetched with its sidebar buttons only until the server restarts; snapshots committed to the
repo survive restarts, and over time they become a price history (opening vs later prices, a track record).

    ODDS_API_KEY=... python3 scripts/snapshot_odds.py --game-odds --td-odds --kalshi

Credits (The Odds API): game odds 6 (2 regions x 3 markets); touchdown odds about 1 per game in the next 7 days.
Kalshi prices are free.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nflpred.odds import fetch_odds  # noqa: E402
from nflpred.props import fetch_event_props, fetch_events  # noqa: E402

OUT = ROOT / "snapshots"


def write_json(name: str, data) -> Path:
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    p.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode()))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-odds", action="store_true", help="moneylines, spreads, totals (6 credits)")
    ap.add_argument("--td-odds", action="store_true", help="anytime touchdown odds (about 1 credit per game)")
    ap.add_argument("--kalshi", action="store_true", help="Kalshi touchdown prices (free)")
    args = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if (args.game_odds or args.td_odds) and not key:
        sys.exit("ODDS_API_KEY is not set: add it under the repo's Settings > Secrets and variables > Actions.")
    failed = False
    if args.game_odds:
        events, usage = fetch_odds(key, "us,eu", "h2h,spreads,totals", save=False)
        p = write_json(f"odds_{stamp}.json.gz", events)
        print(f"game odds: {len(events)} games -> {p.name}; credits left {usage.get('x-requests-remaining')}")
    if args.td_odds:
        out, usage = [], {}
        for ev in fetch_events(key, 7):
            try:
                data, usage = fetch_event_props(key, ev["id"])
                out.append(data)
            except Exception as e:  # one game failing shouldn't lose the rest
                print(f"  touchdown odds failed for {ev.get('away_team')} at {ev.get('home_team')}: {e}")
        if out:
            p = write_json(f"props_{stamp}.json.gz", out)
            print(f"touchdown odds: {len(out)} games -> {p.name}; credits left {usage.get('x-requests-remaining')}")
    if args.kalshi:
        try:
            from nflpred.data import load_games
            from nflpred.kalshi import live_td
            df = live_td(load_games(refresh=True), save=False)
            if len(df):
                OUT.mkdir(exist_ok=True)
                p = OUT / f"kalshi_live_{stamp}.csv.gz"
                df.to_csv(p, index=False, compression="gzip")
                print(f"Kalshi: {len(df)} players -> {p.name}")
        except Exception as e:
            print(f"Kalshi prices failed: {e}")
            failed = not (args.game_odds or args.td_odds)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
