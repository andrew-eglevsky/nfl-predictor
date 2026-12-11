#!/usr/bin/env python3
"""Rebuild the site's track record (assets/track_record.csv) and print the numbers for nflpred/track.py.

    python3 scripts/track_record.py --games data/games.csv      # the raw nflverse games.csv

What the site suggests, replayed on every week from 2010 on at the closing prices in games.csv:

* Boosted parlay: ONE parlay a week from a single pool of moneyline and spread legs (spread legs on
  half-point lines only), one leg per game, 3+ legs, 30% profit boost. Fair chances: the closing price
  with the cut removed (power method, as the site does). The parlay picked is the one with the best
  expected profit for its risk (edges.best_parlays), which grows a bankroll fastest with Kelly stakes.
  Results at 1u a parlay, and at the site's suggested stake (1/4 Kelly of a 100u bankroll, at most 3%).
* Spread parlay: two underdogs of +1.5 to +2.5 teased 6 points, at -120 (scripts/parlay_lab.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from nflpred.edges import best_parlays, kelly_stake  # noqa: E402
from nflpred.odds import devig  # noqa: E402

BOOST, MIN_LEGS = 0.30, 3
STAKE = 10.0


def dec(x):
    x = np.asarray(x, float)
    return np.where(x > 0, 1 + x / 100, 1 + 100 / np.abs(x))


def fair(dh, da):
    return devig(np.c_[1 / np.atleast_1d(dh), 1 / np.atleast_1d(da)], "power")[:, 0]


def week_pool(wk: pd.DataFrame):
    """Legs (leg, game, label, p_win, p_fair, won) and prices (leg, book, price) for one week."""
    legs = []
    for r in wk.itertuples():
        game = f"{r.away_team}@{r.home_team}"
        dh, da = float(dec(r.home_moneyline)), float(dec(r.away_moneyline))
        fh = float(fair(dh, da)[0])
        wh = 1.0 if r.result > 0 else 0.0 if r.result < 0 else np.nan
        legs += [dict(leg=f"ML|{game}|home", game=game, label=f"{r.home_team} to win", p_fair=fh, price=dh, won=wh),
                 dict(leg=f"ML|{game}|away", game=game, label=f"{r.away_team} to win", p_fair=1 - fh, price=da,
                      won=(1 - wh) if wh == wh else np.nan)]
        if pd.notna(r.spread_line) and pd.notna(r.home_spread_odds) and float(r.spread_line) % 1 != 0:
            sh, sa = float(dec(r.home_spread_odds)), float(dec(r.away_spread_odds))
            fs = float(fair(sh, sa)[0])
            ws = 1.0 if r.result - r.spread_line > 0 else 0.0
            legs += [dict(leg=f"SP|{game}|home", game=game, label=f"{r.home_team} {-r.spread_line:+g}", p_fair=fs,
                          price=sh, won=ws),
                     dict(leg=f"SP|{game}|away", game=game, label=f"{r.away_team} {r.spread_line:+g}", p_fair=1 - fs,
                          price=sa, won=1 - ws)]
    L = pd.DataFrame(legs)
    L["p_win"] = L["p_fair"]
    return L, L[["leg", "price"]].assign(book="closing")


def teaser_rows(g: pd.DataFrame) -> pd.DataFrame:
    """Two-team 6-point teasers on underdogs of +1.5 to +2.5, paired in kickoff order within each week."""
    rows = []
    for r in g.dropna(subset=["spread_line"]).itertuples():
        for line, margin in ((-r.spread_line, r.result), (r.spread_line, -r.result)):
            if 1.5 <= line <= 2.5:
                t = margin + line + 6
                rows.append(dict(season=r.season, week=r.week, kickoff=r.kickoff, game_id=r.game_id,
                                 result=1 if t > 0 else (0.5 if t == 0 else 0)))
    legs = pd.DataFrame(rows)
    out = []
    for (s, w), wk in legs.sort_values(["kickoff", "game_id"]).groupby(["season", "week"]):
        res = wk.drop_duplicates("game_id")["result"].to_numpy()
        for i in range(0, len(res) - 1, 2):
            a, b = res[i], res[i + 1]
            u = -1.0 if (a == 0 or b == 0) else 0.0 if (a == 0.5 or b == 0.5) else 100 / 120
            out.append(dict(season=s, u=u))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=str(ROOT / "data" / "games.csv"))
    ap.add_argument("--first", type=int, default=2010)
    args = ap.parse_args()
    g = pd.read_csv(args.games, low_memory=False)
    g = g[(g.season >= args.first) & g.result.notna() & g.home_moneyline.notna() & g.away_moneyline.notna()].copy()
    g["kickoff"] = pd.to_datetime(g["gameday"] + " " + g["gametime"].fillna("13:00"), errors="coerce")

    rows, bank = [], 100.0
    for (s, w), wk in g.sort_values("kickoff").groupby(["season", "week"], sort=True):
        L, P = week_pool(wk)
        res = best_parlays(L, P, ["leg"], boost=BOOST, min_legs=MIN_LEGS, max_legs=6, n=1)
        if not res:
            continue
        r = res[0]
        ch = L.set_index("leg").loc[r["legs_df"]["leg"]]
        if (ch["won"] == 0).any():
            mult = 0.0
        else:
            live = ch[ch["won"] == 1]
            mult = float(live["price"].prod())
            mult = 1 + (mult - 1) * (1 + BOOST) if len(live) >= MIN_LEGS else mult   # a tie voids a leg
        bp = 1 + (r["price"] - 1) * (1 + BOOST)
        units = kelly_stake(r["ev_boosted"], bp, bank, "math")
        bank += units * (mult - 1)
        rows.append(dict(season=s, week=w, legs=len(ch), spread_legs=int(ch.index.str.startswith("SP").sum()),
                         price=bp, p=r["p_fair_all"], exp=r["ev_boosted"], u=mult - 1, kelly=units * (mult - 1),
                         bank=bank))
    B = pd.DataFrame(rows)
    T = teaser_rows(g)
    seasons = range(int(B.season.min()), int(B.season.max()) + 1)
    tab = pd.DataFrame({"boosted": B.groupby("season").u.sum(), "teaser": T.groupby("season").u.sum()}).reindex(seasons, fill_value=0)
    tab["both"] = tab["boosted"] + tab["teaser"]
    tab = tab.round(1)
    tab.index.name = "season"
    tab.reset_index().to_csv(ROOT / "assets" / "track_record.csv", index=False)
    n = len(tab)
    k = B.groupby("season").kelly.sum().reindex(seasons, fill_value=0)
    summ = dict(first=seasons[0], last=seasons[-1], seasons=n,
                boosted=dict(per_season=round(B.u.sum() / n, 1), up=int((tab.boosted > 0).sum()),
                             expected=round(B.exp.sum() / n, 1), worst=round(float(tab.boosted.min()), 1),
                             roi=round(B.u.mean(), 3), n=len(B), hit=round(float((B.u > 0).mean()), 3),
                             avg_legs=round(B.legs.mean(), 1), avg_spread_legs=round(B.spread_legs.mean(), 1),
                             kelly_end=round(bank), kelly_up=int((k > 0).sum())),
                teaser=dict(per_season=round(T.u.sum() / n, 1), up=int((tab.teaser > 0).sum()),
                            roi=round(T.u.mean(), 3), n=len(T)),
                both=dict(per_season=round(tab.both.sum() / n, 1), up=int((tab.both > 0).sum())))
    print(tab.to_string())
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
