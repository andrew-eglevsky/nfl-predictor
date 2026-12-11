#!/usr/bin/env python3
"""Download historical anytime-touchdown odds (The Odds API, PAID plans only) so
td_vs_market.py can score the model against sportsbooks over whole seasons.

    python scripts/fetch_historical_props.py --season 2024            # shows the cost, does nothing
    python scripts/fetch_historical_props.py --season 2024 --yes      # downloads

Props history starts 2023-05-03. Cost: 10 credits per game per market per region, plus 1
per distinct kickoff time to look up event ids: about 2,900 credits a season for one market
in region 'us' (the $30 plan has 20,000). Snapshots are taken --hours-before kickoff and
saved to data/odds/hist/; re-running skips games already saved.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.odds import TEAM_ABBR  # noqa: E402
from nflpred.props import _get  # noqa: E402

BASE = "https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--hours-before", type=float, default=1.5)
    ap.add_argument("--markets", default="player_anytime_td")
    ap.add_argument("--regions", default="us")
    ap.add_argument("--api-key", default=os.environ.get("ODDS_API_KEY"))
    ap.add_argument("--yes", action="store_true", help="actually download (otherwise just show the cost)")
    args = ap.parse_args()

    games = load_games()
    g = games[(games["season"] == args.season) & games["played"]].copy()
    g = g[g["kickoff"] >= "2023-05-03"]
    out_dir = config.DATA_DIR / "odds" / "hist"
    out_dir.mkdir(parents=True, exist_ok=True)
    g["file"] = [out_dir / f"props_{gid}.json" for gid in g["game_id"]]
    todo = g[[not f.exists() for f in g["file"]]].copy()
    et = ZoneInfo("America/New_York")
    todo["snap"] = (todo["kickoff"].dt.tz_localize(et).dt.tz_convert("UTC")
                    - pd.Timedelta(hours=args.hours_before))
    n_mk, n_rg = len(args.markets.split(",")), len(args.regions.split(","))
    times = todo["snap"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").unique()
    cost = len(todo) * 10 * n_mk * n_rg + len(times)
    print(f"{args.season}: {len(g)} played games, {len(todo)} not yet saved -> up to ~{cost:,} credits.")
    if not args.yes:
        print("Nothing downloaded. Add --yes to proceed (needs a paid Odds API plan).")
        return
    if not args.api_key:
        sys.exit("Set ODDS_API_KEY.")
    name = {v: k for k, v in TEAM_ABBR.items()}
    left = None
    for t in times:
        batch = todo[todo["snap"].dt.strftime("%Y-%m-%dT%H:%M:%SZ") == t]
        q = urllib.parse.urlencode({"apiKey": args.api_key, "date": t})
        try:
            evs, usage = _get(f"{BASE}/events?{q}")
        except Exception as e:
            print(f"  events lookup failed at {t}: {e}")
            continue
        ids = {(e["home_team"], e["away_team"]): e["id"] for e in evs.get("data", [])}
        for r in batch.itertuples():
            eid = ids.get((name.get(r.home_team, r.home_team), name.get(r.away_team, r.away_team)))
            if not eid:
                print(f"  no event id for {r.game_id}")
                continue
            q2 = urllib.parse.urlencode({"apiKey": args.api_key, "date": t, "regions": args.regions,
                                         "markets": args.markets, "oddsFormat": "decimal"})
            try:
                body, usage = _get(f"{BASE}/events/{eid}/odds?{q2}")
            except Exception as e:
                print(f"  {r.game_id}: {e}")
                continue
            data = body.get("data") or {}
            data["snapshot_time"] = body.get("timestamp")
            Path(r.file).write_text(json.dumps([data]))
            left = usage.get("x-requests-remaining")
        print(f"  {t}: {len(batch)} games; credits left {left}")
    print(f"saved to {out_dir}. Next: python scripts/td_vs_market.py")


if __name__ == "__main__":
    main()
