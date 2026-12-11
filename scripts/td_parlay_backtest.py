#!/usr/bin/env python3
"""Touchdown parlays on this season's Kalshi history (free), with modeled sportsbook prices.

Kalshi's pregame touchdown prices (data/odds/hist/kalshi_*.json from kalshi_td.py) give a fair
chance for every player; who actually scored comes from data/td_opps_<season>.csv. Sportsbook
prices aren't saved for past weeks (that needs The Odds API's paid historical plan), so each
player's DraftKings/FanDuel price is modeled from a saved snapshot: the books' average payout
relative to Kalshi's chance, by chance band (books pay ~80% of fair on long shots, ~93% on
favorites). The site's picker then builds the week's parlays and they're settled on real results.

    python scripts/td_parlay_backtest.py --snapshot output/td_value_snapshot.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nflpred import config  # noqa: E402
from nflpred.suggest import RISK_TIERS, _norm  # noqa: E402
from parlay_backtest import pick_parlays, settle  # noqa: E402

BINS = [0, .1, .2, .3, .4, .5, 1]


def kalshi_history(folder: Path) -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(folder / "kalshi_*.json")):
        gid = re.sub(r"^kalshi_", "", Path(f).stem)
        ev = json.load(open(f))[0]
        yes, no = {}, {}
        for bk in ev["bookmakers"]:
            for mk in bk["markets"]:
                for oc in mk["outcomes"]:
                    (yes if oc["name"] == "Yes" else no)[oc["description"]] = oc["price"]
        for name, y in yes.items():
            n = no.get(name)
            if n and "D/ST" not in name:
                q, r = 1 / y, 1 / n
                rows.append(dict(game_id=gid, home=ev["home_team"], away=ev["away_team"], player=name, p=q / (q + r)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--hist", default=str(config.DATA_DIR / "odds" / "hist"))
    ap.add_argument("--opps", default=None)
    ap.add_argument("--roster", default=None)
    ap.add_argument("--snapshot", required=True, help="csv with price and p_kalshi per sportsbook TD price")
    args = ap.parse_args()
    k = kalshi_history(Path(args.hist))
    o = pd.read_csv(args.opps or config.DATA_DIR / f"td_opps_{args.season}.csv")
    ro = pd.read_csv(args.roster or config.DATA_DIR / f"roster_{args.season}.csv", low_memory=False)
    sc = o.groupby(["game_id", "player_id"])["tds"].sum().reset_index().merge(
        ro[["gsis_id", "full_name"]].rename(columns={"gsis_id": "player_id"}), on="player_id", how="left")
    sc["nk"] = sc["full_name"].map(_norm)
    k["nk"] = k["player"].map(_norm)
    m = k.merge(sc[["game_id", "nk", "tds"]].drop_duplicates(["game_id", "nk"]), on=["game_id", "nk"], how="left")
    m["scored"] = (m["tds"].fillna(0) > 0).astype(int)
    print(f"{len(m)} player-games, {m['game_id'].nunique()} games; Kalshi average {m['p'].mean():.1%}, "
          f"scored {m['scored'].mean():.1%}")

    snap = pd.read_csv(args.snapshot)
    snap["bin"] = pd.cut(snap["p_kalshi"], BINS)
    ratio = (snap["p_kalshi"] * snap["price"]).groupby(snap["bin"], observed=True).mean()
    print("books pay this share of fair, by Kalshi chance:", {str(i): round(v, 3) for i, v in ratio.items()})
    m["price"] = pd.cut(m["p"], BINS).map(ratio).astype(float) / m["p"]
    m = m.dropna(subset=["price"])
    m = m.assign(week=m["game_id"].str.slice(5, 7).astype(int), game=m["away"] + "@" + m["home"], label=m["player"],
                 won=m["scored"], market=m["p"], p_win=m["p"])
    rows = []
    for wk, g in m.groupby("week"):
        legs = g[g["price"] <= 8.0]
        for tier, picks in pick_parlays(legs, RISK_TIERS["TD"], max_legs=4, pool_size=16).items():
            for ch in picks[:1]:
                mult, _ = settle(ch)
                rows.append(dict(strategy="Most likely, no boost", tier=tier, week=wk, profit=mult - 1,
                                 ev=float(ch["p"].prod() * ch["price"].prod()) - 1))
        for b in (0.25, 0.30, 0.50):
            for tier, picks in pick_parlays(legs, RISK_TIERS["TD"], max_legs=4, pool_size=16, min_legs=3,
                                            objective="ev", pool_by="leg_ev", boost=b).items():
                for ch in picks[:1]:
                    mult, _ = settle(ch)
                    P, D = float(ch["p"].prod()), float(ch["price"].prod())
                    rows.append(dict(strategy=f"Best value, {int(b * 100)}% boost, 3+ legs", tier=tier, week=wk,
                                     profit=(1 + (mult - 1) * (1 + b) if mult > 0 else 0.0) - 1,
                                     ev=P * (1 + (D - 1) * (1 + b)) - 1))
    r = pd.DataFrame(rows)
    s = r.groupby(["strategy", "tier"]).agg(weeks=("profit", "size"), hits=("profit", lambda x: int((x > 0).sum())),
                                            units=("profit", "sum"), expected_per_bet=("ev", "mean"))
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
