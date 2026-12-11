#!/usr/bin/env python3
"""Grade your logged bets and measure closing line value (CLV).

Log every bet you place in bets.csv (template created on first run):
    placed_at,season,week,home,away,market,pick,line,odds,stake,book
    2026-12-10 18:05,2026,15,KC,BUF,spread,home,-2.5,-105,20,fanduel
    2026-12-10 18:06,2026,15,KC,BUF,total,over,47.5,-110,15,draftkings
    2026-12-10 18:07,2026,15,MIA,NYJ,moneyline,away,,+150,10,betmgm

market: spread | total | moneyline.  pick: home | away | over | under.
line: the number on your ticket (spread for your team, e.g. -2.5 / +3; the total for totals).
odds: American odds you got.  Teams: nflverse abbreviations (KC, BUF, LA, LAC, LV ...).

    python scripts/track_bets.py            # refreshes results + closing lines

CLV-EV = the expected value of your bet priced at the CLOSING fair odds (closing line,
vig removed). Consistently positive CLV-EV is the best early evidence of a real edge;
profit alone takes hundreds of bets to mean anything.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.margins import (fit_margin_model, mean_from_spread, mean_from_total, spread_probs,  # noqa: E402
                             total_probs)
from nflpred.odds import american_to_decimal, devig  # noqa: E402

TEMPLATE = "placed_at,season,week,home,away,market,pick,line,odds,stake,book\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bets", default=str(config.ROOT / "bets.csv"))
    ap.add_argument("--games")
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()
    path = Path(args.bets)
    if not path.exists():
        path.write_text(TEMPLATE)
        sys.exit(f"Created {path}. Add your bets (one per line) and run again.")
    bets = pd.read_csv(path)
    if bets.empty:
        sys.exit(f"{path} has no bets yet.")

    games = load_games(args.games, refresh=not (args.games or args.no_refresh))
    mm = fit_margin_model(games)
    g = games.rename(columns={"home_team": "home_raw", "away_team": "away_raw"})
    b = bets.merge(g, left_on=["season", "week", "home", "away"], right_on=["season", "week", "home_raw", "away_raw"],
                   how="left", suffixes=("", "_g"))
    missing = b["game_id"].isna()
    if missing.any():
        print("Could not match these bets to a game (check season/week/team abbreviations):")
        print(b.loc[missing, bets.columns].to_string(index=False))
    b = b[~missing].copy()

    d = american_to_decimal(b["odds"].astype(float))
    b["dec"] = d
    is_home = b["pick"].str.lower().eq("home")
    is_over = b["pick"].str.lower().eq("over")
    mk = b["market"].str.lower()

    # ---------------- grade
    result = np.full(len(b), np.nan)
    pm = np.where(is_home, b["result"], -b["result"])          # margin from the pick's side
    sp = mk.eq("spread").to_numpy()
    result[sp] = np.sign(pm[sp] + b.loc[sp, "line"].astype(float))
    tt = mk.eq("total").to_numpy()
    diff = (b["total"] - b["line"].astype(float)).to_numpy()
    result[tt] = np.where(is_over[tt], np.sign(diff[tt]), -np.sign(diff[tt]))
    ml = mk.eq("moneyline").to_numpy()
    result[ml] = np.sign(pm[ml])
    result[~b["played"].to_numpy()] = np.nan
    b["outcome"] = np.select([result > 0, result < 0, result == 0], ["win", "loss", "push"], "pending")
    b["profit"] = np.where(result > 0, b["stake"] * (d - 1), np.where(result < 0, -b["stake"], 0.0))
    b.loc[b["outcome"] == "pending", "profit"] = np.nan

    # ---------------- CLV: EV of your ticket at closing fair odds
    clv = np.full(len(b), np.nan)
    close_pts = np.full(len(b), np.nan)
    if sp.any():
        x = b[sp]
        hs = american_to_decimal(x["home_spread_odds"].fillna(-110))
        as_ = american_to_decimal(x["away_spread_odds"].fillna(-110))
        p_home = devig(np.c_[1 / hs, 1 / as_])[:, 0]
        mu = mean_from_spread(p_home, x["spread_line"].to_numpy(float), mm)
        # your ticket in home-line terms: home -2.5 -> home must win by > 2.5 -> line_home 2.5
        tick_home = np.where(is_home[sp], -x["line"].astype(float), x["line"].astype(float))
        w, p, l = spread_probs(mu, tick_home, mm)
        pw, pl = np.where(is_home[sp], w, l), np.where(is_home[sp], l, w)
        clv[sp] = pw * (x["dec"] - 1) - pl
        close_pts[sp] = np.where(is_home[sp], x["line"].astype(float) + x["spread_line"],
                                 x["line"].astype(float) - x["spread_line"])
    if tt.any():
        x = b[tt]
        o = american_to_decimal(x["over_odds"].fillna(-110))
        u = american_to_decimal(x["under_odds"].fillna(-110))
        p_over = devig(np.c_[1 / o, 1 / u])[:, 0]
        mu = mean_from_total(p_over, x["total_line"].to_numpy(float), mm)
        ov, p, un = total_probs(mu, x["line"].astype(float).to_numpy(), mm)
        pw, pl = np.where(is_over[tt], ov, un), np.where(is_over[tt], un, ov)
        clv[tt] = pw * (x["dec"] - 1) - pl
        close_pts[tt] = np.where(is_over[tt], x["total_line"] - x["line"].astype(float),
                                 x["line"].astype(float) - x["total_line"])
    if ml.any():
        x = b[ml]
        hd, ad = american_to_decimal(x["home_moneyline"]), american_to_decimal(x["away_moneyline"])
        ph = devig(np.c_[1 / hd, 1 / ad])[:, 0]
        pw = np.where(is_home[ml], ph, 1 - ph)
        clv[ml] = pw * (x["dec"] - 1) - (1 - pw)
    b["clv_ev"] = clv
    b["clv_points"] = close_pts   # + = you got a better number than the close

    show = b[["placed_at", "away", "home", "market", "pick", "line", "odds", "stake", "book",
              "outcome", "profit", "clv_points", "clv_ev"]].copy()
    show["clv_ev"] = (show["clv_ev"] * 100).round(1)
    pd.set_option("display.width", 220)
    print(show.to_string(index=False))

    done = b[b["outcome"] != "pending"]
    staked = done["stake"].sum()
    print(f"\nSettled bets: {len(done)}  staked ${staked:,.0f}  profit ${done['profit'].sum():,.2f}  "
          f"ROI {done['profit'].sum() / staked:.1%}" if staked else "\nNo settled bets yet.")
    c = b["clv_ev"].dropna()
    if len(c):
        print(f"Closing line value: average {c.mean():+.1%} per bet; {(c > 0).mean():.0%} of bets beat the close "
              f"({len(c)} bets with closing prices).")
        print("Rule of thumb: positive average CLV over 100+ bets suggests a real edge; negative means stop.")
    b.to_csv(config.OUTPUT_DIR / "bets_graded.csv", index=False)


if __name__ == "__main__":
    main()
