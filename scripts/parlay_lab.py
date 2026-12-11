#!/usr/bin/env python3
"""Ways to make parlays pay: research on 2010-2026 closing moneylines and spreads.

    python scripts/parlay_lab.py --games data/games.csv

A. Pickers: the site's (most likely to hit in the payout range) vs highest expected value,
   two-leg only, and pools built from the best-value legs. $10 on the top parlay per risk level.
B. Singles by price: does any slice of moneylines (big favorites, small dogs...) beat the cut?
C. Profit boosts: what the site's parlays return with a sportsbook profit boost, and the boost
   each risk level needs to break even.
D. Wong teasers: two-team 6-point teasers on legs that cross both 3 and 7, season by season.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parlay_backtest import STAKE, game_table, pick_parlays, settle, week_legs  # noqa: E402
from nflpred.suggest import RISK_TIERS  # noqa: E402


def run_picker(wide, src, **kw) -> pd.DataFrame:
    rows = []
    for (season, week), wk in wide.groupby(["season", "week"]):
        base = week_legs(wk)
        legs = base.assign(p_win=base[src])
        for tier, picks in pick_parlays(legs, RISK_TIERS["ML"], **kw).items():
            for ch in picks[:1]:
                mult, status = settle(ch)
                rows.append(dict(season=season, week=week, tier=tier, legs=len(ch), price=float(ch["price"].prod()),
                                 p=float(ch["p_win"].prod()), p_vegas=float(ch["market"].prod()),
                                 won=status.startswith("won"), mult=mult))
    return pd.DataFrame(rows)


def summary(b: pd.DataFrame, boost: float = 0.0) -> pd.Series:
    pay = np.where(b["won"], 1 + (b["mult"] - 1) * (1 + boost), 0.0) * STAKE
    prof = pay - STAKE
    by_season = pd.Series(prof).groupby(b["season"].to_numpy()).sum()
    return pd.Series({"parlays": len(b), "hit": int(b["won"].sum()), "avg_payout": round(b["price"].mean(), 2),
                      "profit": round(prof.sum()), "roi": round(prof.sum() / (STAKE * len(b)), 3),
                      "seasons_up": f"{int((by_season > 0).sum())}/{len(by_season)}"})


def teaser_legs(wide: pd.DataFrame) -> pd.DataFrame:
    """Every team's spread, teased 6 points. spread_line = home team's expected margin."""
    rows = []
    for gid, r in wide.dropna(subset=["spread_line"]).iterrows():
        for side, line, margin in (("home", -r.spread_line, r.result), ("away", r.spread_line, -r.result)):
            t = margin + line + 6
            rows.append(dict(season=r.season, week=r.week, kickoff=r.kickoff, game_id=gid, side=side, line=line,
                             total=r.total_line, result=1 if t > 0 else (0.5 if t == 0 else 0)))
    return pd.DataFrame(rows)


def teaser_season(legs: pd.DataFrame, price: float) -> pd.DataFrame:
    """Pair qualifying legs within each week in kickoff order (different games) into 2-team teasers."""
    out = []
    for (s, w), wk in legs.sort_values("kickoff").groupby(["season", "week"]):
        wk = wk.drop_duplicates("game_id")
        r = wk["result"].to_numpy()
        for i in range(0, len(r) - 1, 2):
            a, b = r[i], r[i + 1]
            if a == 0 or b == 0:
                pay = 0.0
            elif a == 0.5 or b == 0.5:
                pay = STAKE                      # a push in a 2-team teaser: stake back
            else:
                pay = STAKE * price
            out.append(dict(season=s, profit=pay - STAKE))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--first", type=int, default=2010)
    args = ap.parse_args()
    wide = game_table(args.games, args.first)
    print(f"{len(wide)} games, {wide['season'].min()}-{wide['season'].max()}\n")

    # A. pickers ------------------------------------------------------------------------------
    pickers = {
        "site (most likely in range)": dict(),
        "highest expected value": dict(objective="ev"),
        "highest EV, best-value legs first": dict(objective="ev", pool_by="leg_ev"),
        "two legs only": dict(max_legs=2),
        "two legs, highest EV": dict(max_legs=2, objective="ev", pool_by="leg_ev"),
    }
    print("=== A. Pickers: top parlay per risk level per week, $10 each ===")
    res = {}
    for src in ("blend", "market", "model"):
        for name, kw in pickers.items():
            b = run_picker(wide, src, **kw)
            res[(src, name)] = b
            for tier in ["Safer", "Balanced", "Long Shot", "all"]:
                bb = b if tier == "all" else b[b["tier"] == tier]
                s = summary(bb)
                print(f"{src:7s} | {name:34s} | {tier:9s} | " + " ".join(f"{k}={v}" for k, v in s.items()))
        print()

    # B. singles by price ---------------------------------------------------------------------
    print("=== B. $10 on every moneyline, by price (2010-2026 closing lines) ===")
    allv = pd.concat([week_legs(wk).assign(season=s) for (s, w), wk in wide.groupby(["season", "week"])])
    allv = allv.dropna(subset=["won"])
    allv["bucket"] = pd.cut(allv["price"], [1, 1.2, 1.4, 1.67, 2.0, 2.5, 3.5, 6, 100],
                            labels=["-500+", "-250..-500", "-150..-250", "-100..-150", "+100..+150",
                                    "+150..+250", "+250..+500", "+500+"])
    t = allv.groupby("bucket", observed=True).apply(lambda d: pd.Series({
        "bets": len(d), "win_rate": d["won"].mean(), "vegas_said": d["market"].mean(),
        "roi": (d["won"] * d["price"]).mean() - 1}))
    print(t.round(3).to_string(), "\n")

    # C. profit boosts ------------------------------------------------------------------------
    print("=== C. Profit boosts on the site's parlays (boost multiplies the profit when it wins) ===")
    for src in ("blend", "market"):
        b = res[(src, "site (most likely in range)")]
        for tier in ["Safer", "Balanced", "Long Shot"]:
            bb = b[b["tier"] == tier]
            line = []
            for boost in (0, 0.2, 0.25, 0.3, 0.5):
                line.append(f"{int(boost * 100)}%: {summary(bb, boost)['roi']:+.1%}")
            # boost needed to break even if Vegas's chances are right
            ev = (bb["p_vegas"] * bb["price"]).mean()
            need = ((1 / bb["p_vegas"] - 1) / (bb["price"] - 1)).mean() - 1
            print(f"{src:7s} {tier:9s} " + " | ".join(line) + f" | break-even boost (Vegas odds) ~{need:.0%}")
    print()

    # D. Wong teasers -------------------------------------------------------------------------
    print("=== D. Two-team 6-point teasers ===")
    legs = teaser_legs(wide)
    dog = legs[(legs["line"] >= 1.5) & (legs["line"] <= 2.5)]
    fav = legs[(legs["line"] <= -7.5) & (legs["line"] >= -8.5)]
    for name, L in (("Wong dogs +1.5..+2.5", dog), ("Wong favorites -7.5..-8.5", fav),
                    ("Wong both", pd.concat([dog, fav])), ("Wong dogs, total under 49", dog[dog["total"] < 49]),
                    ("every leg (no filter)", legs)):
        dec = L[L["result"] != 0.5]
        rate = dec["result"].mean()
        line = f"{name:28s} legs={len(L):5d} leg win rate={rate:.1%}"
        for am, price in (("-120", 1 + 100 / 120), ("-130", 1 + 100 / 130), ("-140", 1 + 100 / 140)):
            ts = teaser_season(L, price)
            line += f" | at {am}: {len(ts)} teasers, profit ${ts['profit'].sum():+.0f} ({ts['profit'].sum() / (STAKE * len(ts)):+.1%})"
        print(line)
    ts = teaser_season(dog, 1 + 100 / 120).groupby("season")["profit"].agg(["size", "sum"])
    ts.columns = ["teasers", "profit_at_-120"]
    print("\nWong dog teasers by season ($10 each, -120):")
    print(ts.round(0).to_string())


if __name__ == "__main__":
    main()
