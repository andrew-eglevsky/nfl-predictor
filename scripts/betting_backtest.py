#!/usr/bin/env python3
"""Can the models make money against real closing lines? (Run run_backtest.py first.)

    python scripts/betting_backtest.py

Uses the walk-forward predictions in output/predictions.csv (every game predicted only
with earlier seasons) and the closing prices in nflverse games.csv (actual spread / total
juice and moneylines when available, else -110). Reports, for each strategy and edge
threshold: bets, win rate, ROI per unit staked and a 95% confidence interval for ROI.
A strategy only counts as an edge if the whole interval sits above zero.

Also reports "pick fewer games": straight-up accuracy if you only call games above a
confidence threshold.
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
from nflpred.odds import american_to_decimal, devig  # noqa: E402


def dec_or_110(x):
    d = american_to_decimal(pd.to_numeric(x, errors="coerce").fillna(-110))
    return pd.Series(d, index=x.index)


def summarize(profit: pd.Series, won: pd.Series, label: dict) -> dict:
    n = int(profit.notna().sum())
    if n == 0:
        return {**label, "bets": 0}
    roi = profit.mean()
    se = profit.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    decided = won.dropna()
    return {**label, "bets": n, "win_pct": decided.mean() if len(decided) else np.nan,
            "roi": roi, "roi_lo95": roi - 1.96 * se, "roi_hi95": roi + 1.96 * se,
            "edge?": "YES" if roi - 1.96 * se > 0 else "no"}


def settle(cover: pd.Series, price_dec: pd.Series):
    """cover: 1 win, 0 loss, NaN push -> profit per unit staked, win flag."""
    profit = np.where(cover.isna(), 0.0, np.where(cover == 1, price_dec - 1, -1.0))
    return pd.Series(profit, index=cover.index), cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games")
    ap.add_argument("--preds", default=str(config.OUTPUT_DIR / "predictions.csv"))
    ap.add_argument("--recent", type=int, default=2018, help="also report seasons >= this")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()

    games = load_games(args.games)
    preds = pd.read_csv(args.preds)
    extra = ["game_id", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds",
             "home_moneyline", "away_moneyline", "wind", "indoors", "total"]
    g = games[[c for c in extra if c in games.columns]]
    p = preds.merge(g, on="game_id", how="left", suffixes=("", "_g"))
    p = p[p["played"].astype(bool) & p["spread_line"].notna()]
    p["total_actual"] = p["home_score"] + p["away_score"]

    rows = []
    periods = {"all": p["season"] >= 0, f"{args.recent}+": p["season"] >= args.recent}

    # ---------------------------------------------------------------- 1. pick fewer games
    sel = []
    for model in ["market", "blend_w", "stats_lr"]:
        d = p[(p["model"] == model) & (p["result"] != 0)]
        conf = np.maximum(d["p"], 1 - d["p"])
        correct = (d["p"] >= 0.5) == (d["result"] > 0)
        for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]:
            m = conf >= t
            sel.append({"model": model, "min_confidence": t, "games": int(m.sum()),
                        "share_of_games": m.mean(), "accuracy": correct[m].mean()})
    sel = pd.DataFrame(sel)

    # ---------------------------------------------------------------- 2. spreads
    for model in ["elo", "qbelo", "stats_lr", "stats_gbm", "blend_lr"]:
        d = p[p["model"] == model]
        edge = d["margin"] - d["spread_line"]
        for thr in [0, 1, 2, 3, 4, 5]:
            m = (edge.abs() >= thr) & (edge != 0)
            x = d[m]
            home = edge[m] > 0
            price = np.where(home, dec_or_110(x["home_spread_odds"]), dec_or_110(x["away_spread_odds"]))
            res = x["result"] - x["spread_line"]
            cover = pd.Series(np.where(res == 0, np.nan, ((res > 0) == home).astype(float)), index=x.index)
            prof, won = settle(cover, pd.Series(price, index=x.index))
            for per, pm in periods.items():
                k = pm[x.index]
                rows.append(summarize(prof[k], won[k], {"market": "spread", "strategy": f"{model} edge >= {thr} pts", "period": per}))

    # ---------------------------------------------------------------- 3. moneylines
    has_ml = p["home_moneyline"].notna() & p["away_moneyline"].notna()
    for model in ["qbelo", "stats_lr", "blend_lr"]:
        d = p[(p["model"] == model) & has_ml]
        dh, da = dec_or_110(d["home_moneyline"]), dec_or_110(d["away_moneyline"])
        mk = devig(np.c_[1 / dh, 1 / da], "power")[:, 0]
        edge = d["p"].to_numpy() - mk
        for thr in [0.02, 0.04, 0.06, 0.08, 0.10]:
            bet_home = edge >= thr
            bet_away = -edge >= thr
            m = bet_home | bet_away
            x = d[m]
            price = np.where(bet_home[m], dh[m], da[m])
            cover = pd.Series(np.where(x["result"] == 0, np.nan, ((x["result"] > 0) == bet_home[m]).astype(float)), index=x.index)
            prof, won = settle(cover, pd.Series(price, index=x.index))
            for per, pm in periods.items():
                k = pm[x.index]
                rows.append(summarize(prof[k], won[k], {"market": "moneyline", "strategy": f"{model} prob edge >= {thr:.0%}", "period": per}))

    # ---------------------------------------------------------------- 4. totals
    for model in ["stats_lr", "blend_lr"]:
        d = p[(p["model"] == model) & p["total_line"].notna()]
        edge = d["total"] - d["total_line"]
        for thr in [1, 2, 3, 4, 5]:
            m = (edge.abs() >= thr)
            x = d[m]
            over = edge[m] > 0
            price = np.where(over, dec_or_110(x["over_odds"]), dec_or_110(x["under_odds"]))
            res = x["total_actual"] - x["total_line"]
            cover = pd.Series(np.where(res == 0, np.nan, ((res > 0) == over).astype(float)), index=x.index)
            prof, won = settle(cover, pd.Series(price, index=x.index))
            for per, pm in periods.items():
                k = pm[x.index]
                rows.append(summarize(prof[k], won[k], {"market": "total", "strategy": f"{model} edge >= {thr} pts", "period": per}))

    # ---------------------------------------------------------------- 5. wind unders
    d = p[(p["model"] == "market") & p["total_line"].notna() & (p["indoors"] == 0) & p["wind"].notna()]
    for w in [10, 15, 20, 25]:
        x = d[d["wind"] >= w]
        res = x["total_actual"] - x["total_line"]
        cover = pd.Series(np.where(res == 0, np.nan, (res < 0).astype(float)), index=x.index)
        prof, won = settle(cover, dec_or_110(x["under_odds"]))
        for per, pm in periods.items():
            k = pm[x.index]
            rows.append(summarize(prof[k], won[k], {"market": "total", "strategy": f"under when wind >= {w} mph", "period": per}))

    res = pd.DataFrame(rows)
    out = Path(args.out)
    res.to_csv(out / "betting_backtest.csv", index=False)
    sel.to_csv(out / "pick_fewer_games.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print("\n=== Pick fewer games: straight-up accuracy above a confidence threshold ===")
    show = sel.copy()
    show["share_of_games"] = (show["share_of_games"] * 100).round(1)
    show["accuracy"] = (show["accuracy"] * 100).round(1)
    print(show.pivot_table(index="min_confidence", columns="model", values=["accuracy", "share_of_games"]).to_string())

    print("\n=== Betting vs closing lines (ROI per unit; edge? = 95% CI above zero) ===")
    r = res.copy()
    for c in ["win_pct", "roi", "roi_lo95", "roi_hi95"]:
        r[c] = (r[c] * 100).round(1)
    print(r[r["period"] == "all"].drop(columns="period").to_string(index=False))
    print(f"\n--- seasons {args.recent}+ only ---")
    print(r[r["period"] != "all"].drop(columns="period").to_string(index=False))
    print(f"\nsaved -> {out / 'betting_backtest.csv'}, {out / 'pick_fewer_games.csv'}")
    print("Note: testing many strategies guarantees a few look good by luck. Trust only edges that "
          "hold in both periods and have plausible reasons.")


if __name__ == "__main__":
    main()
