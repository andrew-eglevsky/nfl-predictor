#!/usr/bin/env python3
"""Free touchdown odds history from Kalshi (prediction market), to test our TD model against a
real two-way market on games already played. No account or key needed: Kalshi's market data
API is public.

    python3 scripts/kalshi_td.py                 # download every settled "1+ TD" market + its price
                                                 # just before kickoff (cached), then score
    python3 scripts/kalshi_td.py --season 2026   # one season
    python3 scripts/kalshi_td.py --no-score      # download only
    python3 scripts/kalshi_td.py --live          # this week's Kalshi touchdown chances (saved for the app)
    python3 scripts/kalshi_td.py --hours-before 48   # prices 48 hours before kickoff instead: can our
                                                 # model beat Kalshi EARLY, and does Kalshi's price
                                                 # move toward our number by kickoff? (run once
                                                 # without --hours-before first, for the closing prices)

What it does
  1. Lists Kalshi's KXNFLTD markets ("<player>: 1+ touchdowns") that have settled.
  2. For each, reads the hourly price candles and keeps the last bid/ask before kickoff.
  3. Saves one odds snapshot per game in data/odds/hist/kalshi_<game_id>.json, in the same
     format as sportsbook snapshots: Yes price = ask + Kalshi's taker fee, No price = 1 - bid + fee.
  4. Runs scripts/td_vs_market.py on those games: our usage model vs Kalshi's prices
     (Brier, log loss) and a betting test at Kalshi's after-fee prices.

Kalshi's taker fee: 7% x price x (1 - price) per contract (largest near 50 cents).
Thin markets give unreliable prices, so markets with a pre-game bid/ask spread wider than
--max-spread (default 10 cents) or volume under --min-volume are left out.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402

from nflpred.kalshi import (CACHE, SERIES, fee, get, list_markets, live_td, match_game,  # noqa: E402
                           num as f, one_plus, parse_event)


def pregame_quote(ticker: str, kickoff_utc: pd.Timestamp, hours_before: float = 0.0) -> dict:
    """Last hourly bid/ask/trade before kickoff (or before kickoff minus hours_before), cached per market."""
    window = max(36, int(np.ceil(hours_before)) + 12)
    cache = CACHE / "candles" / (f"{ticker}.json" if window == 36 else f"{ticker}_{window}h.json")
    if cache.exists():
        r = json.loads(cache.read_text())
    else:
        end = int(kickoff_utc.timestamp())
        params = {"start_ts": end - window * 3600, "end_ts": end, "period_interval": 60,
                  "include_latest_before_start": "true"}
        r = get(f"/series/{SERIES}/markets/{ticker}/candlesticks", params)
        if not r or not r.get("candlesticks"):
            r = get(f"/historical/markets/{ticker}/candlesticks", params) or {"candlesticks": []}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(r))
    best = None
    cutoff = int(kickoff_utc.timestamp() - hours_before * 3600)
    for c in r.get("candlesticks", []):
        if int(c.get("end_period_ts", 0)) <= cutoff:
            best = c
    if best is None:
        return {}
    yb, ya, pr = best.get("yes_bid", {}) or {}, best.get("yes_ask", {}) or {}, best.get("price", {}) or {}
    return {"bid": f(yb.get("close_dollars")), "ask": f(ya.get("close_dollars")),
            "last": f(pr.get("close_dollars")) if pr.get("close_dollars") is not None else f(pr.get("previous_dollars"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, nargs="*", help="only these seasons (default: every one Kalshi has)")
    ap.add_argument("--max-spread", type=float, default=0.10, help="skip markets with a wider pre-game bid/ask (dollars)")
    ap.add_argument("--min-volume", type=float, default=500, help="skip markets that traded fewer contracts")
    ap.add_argument("--max-games", type=int, default=None, help="stop after this many games (testing)")
    ap.add_argument("--no-score", action="store_true", help="download only; don't run td_vs_market.py")
    ap.add_argument("--live", action="store_true", help="this week's open markets instead of history")
    ap.add_argument("--hours-before", type=float, default=0.0,
                    help="use each market's price this many hours before kickoff (default: just before kickoff)")
    ap.add_argument("--injuries", action="store_true", help="also score the model with injury features")
    ap.add_argument("--games")
    args = ap.parse_args()
    H = args.hours_before
    tag = "close" if H <= 0 else f"early{H:g}h"

    games = load_games(args.games)
    if args.live:
        df = live_td(games, args.max_spread)
        if df.empty:
            sys.exit("No open Kalshi touchdown markets for upcoming games right now.")
        pd.set_option("display.width", 160)
        for gid, d in df.dropna(subset=["p_kalshi"]).groupby("game_id"):
            d = d.sort_values("p_kalshi", ascending=False).head(8)
            print(f"\n{d['away'].iloc[0]} @ {d['home'].iloc[0]}")
            for r in d.itertuples():
                print(f"  {r.player:<26} {r.p_kalshi:5.0%}   buy Yes at {r.ask:.2f} (+fee)")
        print(f"\nsaved for the app: data/odds/kalshi_live_*.csv ({len(df)} markets, "
              f"{int(df['p_kalshi'].notna().sum())} with a tight price)")
        return
    g = games[games["played"]].copy()
    codes = set(g["home_team"]) | set(g["away_team"])
    g["date"] = g["gameday"].dt.normalize()
    by_date = {}
    for _, row in g.iterrows():
        by_date.setdefault(row["date"], []).append(row)

    print("listing Kalshi touchdown markets ...")
    mk = one_plus(list_markets("settled") + list_markets(historical=True))
    print(f"  {len(mk):,} settled '1+ touchdown' markets")
    if not mk:
        sys.exit("No settled Kalshi touchdown markets found.")

    rows, unmatched = [], set()
    by_event = {}
    for m in mk:
        by_event.setdefault(m["event_ticker"], []).append(m)
    events = sorted(by_event)
    done = 0
    for ev in events:
        date, teams = parse_event(ev)
        game = match_game(date, teams, by_date, codes) if date is not None else None
        if game is None:
            unmatched.add(ev)
            continue
        if args.season and int(game["season"]) not in args.season:
            continue
        kick = pd.Timestamp(game["kickoff"]).tz_localize("America/New_York").tz_convert("UTC")
        for m in by_event[ev]:
            q = pregame_quote(m["ticker"], kick, H)
            name = str(m.get("title", "")).split(":")[0].strip()
            rows.append({"game_id": game["game_id"], "season": int(game["season"]), "week": int(game["week"]),
                         "home": game["home_team"], "away": game["away_team"], "kickoff_utc": kick.isoformat(),
                         "player": name, "ticker": m["ticker"], "volume": f(m.get("volume_fp", m.get("volume"))),
                         "result": m.get("result"), **q})
        done += 1
        if done % 10 == 0:
            print(f"  {done} games ...")
        if args.max_games and done >= args.max_games:
            break
    if unmatched:
        print(f"  ({len(unmatched)} Kalshi events not matched to the schedule, e.g. {sorted(unmatched)[:3]})")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("No Kalshi markets matched played games.")
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE / f"kalshi_td_prices_{tag}.csv", index=False)

    ok = (df["bid"] > 0) & (df["ask"] < 1) & (df["ask"] > df["bid"]) & \
         ((df["ask"] - df["bid"]) <= args.max_spread) & (df["volume"].fillna(0) >= args.min_volume)
    use = df[ok].copy()
    print(f"\n{len(df):,} player markets in {df['game_id'].nunique()} games; "
          f"{len(use):,} have a usable pre-game price (spread <= {args.max_spread:.2f}, volume >= {args.min_volume:.0f})")
    if use.empty:
        sys.exit("Nothing usable.")
    use["mid"] = (use["bid"] + use["ask"]) / 2
    hit = use["result"].astype(str).str.lower().eq("yes")
    when = "just before kickoff" if H <= 0 else f"{H:g} hours before kickoff"
    print(f"Kalshi calibration check ({when}): average price {use['mid'].mean():.3f}, "
          f"actual scoring rate {hit.mean():.3f}")

    # one odds snapshot per game, in the sportsbook snapshot format td_vs_market.py reads
    hist = config.DATA_DIR / "odds" / ("hist" if H <= 0 else f"hist_{tag}")   # td_vs_market's default reads hist/ only
    hist.mkdir(parents=True, exist_ok=True)
    files = []
    for gid, d in use.groupby("game_id"):
        r0 = d.iloc[0]
        outcomes = []
        for _, x in d.iterrows():
            yes_cost = x["ask"] + fee(x["ask"])
            no_cost = (1 - x["bid"]) + fee(1 - x["bid"])
            outcomes += [{"name": "Yes", "description": x["player"], "price": round(1 / yes_cost, 4)},
                         {"name": "No", "description": x["player"], "price": round(1 / no_cost, 4)}]
        ev = {"id": f"kalshi_{gid}", "commence_time": r0["kickoff_utc"], "home_team": r0["home"],
              "away_team": r0["away"],
              "bookmakers": [{"key": "kalshi", "markets": [{"key": "player_anytime_td", "outcomes": outcomes}]}]}
        p = hist / f"kalshi_{gid}.json"
        p.write_text(json.dumps([ev]))
        files.append(str(p))
    print(f"saved {len(files)} game snapshots to {hist}/kalshi_*.json")

    if not args.no_score:
        print("\nscoring our model vs Kalshi (td_vs_market.py) ...")
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "td_vs_market.py"), "--snapshots", *files]
        if args.games:
            cmd += ["--games", args.games]
        if args.injuries:
            cmd += ["--injuries"]
        res = config.OUTPUT_DIR / "td_vs_market.csv"
        res.unlink(missing_ok=True)
        subprocess.run(cmd, check=False)
        if res.exists():
            mine = config.OUTPUT_DIR / f"td_vs_market_{tag}.csv"
            shutil.copy(res, mine)
            close = config.OUTPUT_DIR / "td_vs_market_close.csv"
            if H > 0 and close.exists():
                price_moves(pd.read_csv(mine), pd.read_csv(close), H)
            elif H > 0:
                print("\n(Run once without --hours-before to get closing prices; then the price-move test runs.)")


def price_moves(early: pd.DataFrame, close: pd.DataFrame, hours: float):
    """Does Kalshi's price move toward our model between the early price and kickoff?
    If it does, our model knows something the market learns later: bet early, beat the close."""
    m = early.merge(close[["game_id", "player_id", "p_market"]].rename(columns={"p_market": "p_close"}),
                    on=["game_id", "player_id"])
    if len(m) < 100:
        print(f"\n(price-move test: only {len(m)} player-games have both prices)")
        return
    edge = (m["p_model"] - m["p_market"]).to_numpy()
    move = (m["p_close"] - m["p_market"]).to_numpy()
    rows = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08):
        k = (np.abs(edge) >= max(thr, 1e-9)) & (move != 0)
        if k.sum() < 30:
            continue
        toward = np.sign(move[k]) == np.sign(edge[k])
        rows.append({"model differs from early price by": f"{thr:.0%}+", "player-games (price moved)": int(k.sum()),
                     "moved toward our model": f"{100 * toward.mean():.1f}%",
                     "avg move toward our model (pts)": round(100 * float(np.mean(np.sign(edge[k]) * move[k])), 2)})
    print(f"\n=== Does Kalshi's price move toward our model between {hours:g} hours out and kickoff? ===")
    print(f"correlation between our disagreement and the later move: {np.corrcoef(edge, move)[0, 1]:+.3f}")
    print(pd.DataFrame(rows).to_string(index=False))
    print("50% = coin flip. Clearly above 55% with a positive average move = our model sees news before the market\n"
          "prices it, and betting early at Kalshi or a sportsbook would beat the closing price.\n"
          "Note: our model uses the closing game spread and total for team points, a small head start.")


if __name__ == "__main__":
    main()
