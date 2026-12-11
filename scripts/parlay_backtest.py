#!/usr/bin/env python3
"""How the site's moneyline parlays would have done, season by season.

Every week of every test season, the same picker the site uses (suggest.risk_parlays: one leg per
game, the parlay most likely to hit whose payout is in the risk level's range) chooses a Safer,
Balanced and Long Shot parlay, and $10 goes on each. Win chances come from each of the site's
three sources, all predicted walk-forward (each season's model is trained only on earlier
seasons). Prices are the closing moneylines in nflverse's schedule file (one price per team).

    python scripts/parlay_backtest.py --games data/games.csv --first 2010

Writes output/parlay_backtest_bets.csv (every parlay) and output/parlay_backtest_seasons.csv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.backtest import tune_elo_params, walk_forward  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.models import default_models  # noqa: E402
from nflpred.suggest import RISK_TIERS  # noqa: E402

STAKE = 10.0
SOURCES = {"model": "Your model", "blend": "Your model + Vegas line", "market": "Vegas"}


def decimal(ml):
    ml = np.asarray(ml, float)
    return np.where(ml > 0, 1 + ml / 100, 1 + 100 / np.abs(ml))


@lru_cache(maxsize=None)
def combos(n: int, k: int) -> np.ndarray:
    return np.array(list(itertools.combinations(range(n), k)), dtype=np.int16).reshape(-1, k)


def pick_parlays(legs: pd.DataFrame, tiers, max_legs=6, pool_size=18, per_game=2, n=1, min_legs=2,
                 objective: str = "likely", pool_by: str = "p_win", max_ev: float = 0.25, boost: float = 0.0) -> dict:
    """Same choice as suggest.risk_parlays for a single sportsbook, vectorized (defaults = the site).
    objective "likely": highest chance all legs hit; "ev": highest expected value (chance x payout).
    legs: game, label, p_win, price. Returns {tier: [rows of the chosen legs, ...]}."""
    bp = legs.dropna(subset=["p_win", "price"])
    bp = bp[(bp["p_win"] * bp["price"] - 1) <= max_ev].assign(leg_ev=lambda x: x["p_win"] * x["price"] - 1)
    pool = (bp.sort_values(pool_by, ascending=False).groupby("game").head(per_game)
              .head(pool_size).reset_index(drop=True))
    out = {name: [] for name, _, _ in tiers}
    if len(pool) < 2:
        return out
    p, d = pool["p_win"].to_numpy(float), pool["price"].to_numpy(float)
    gcode = pd.factorize(pool["game"])[0]
    best = {name: [] for name, _, _ in tiers}       # (p_all, price, idx)
    for k in range(min_legs, min(max_legs, len(pool)) + 1):
        c = combos(len(pool), k)
        g = np.sort(gcode[c], axis=1)
        ok = (np.diff(g, axis=1) != 0).all(axis=1)
        c = c[ok]
        if not len(c):
            continue
        price, pall = d[c].prod(axis=1), p[c].prod(axis=1)
        for name, lo, hi in tiers:
            m = (price >= lo) & (price < hi)
            if m.any():
                score = pall[m] if objective == "likely" else pall[m] * (1 + (price[m] - 1) * (1 + boost))
                order = np.lexsort((-price[m], -score))[:n]
                best[name] += [(score[i], price[m][i], c[m][i]) for i in order]
    for name in best:
        for pa, pr, idx in sorted(best[name], key=lambda t: (t[0], t[1]), reverse=True)[:n]:
            out[name].append(pool.iloc[list(idx)])
    return out


def settle(chosen: pd.DataFrame) -> tuple[float, str]:
    """Payout multiple (0 if lost) and status. A tied game voids that leg, as sportsbooks do."""
    if (chosen["won"] == 0).any():
        return 0.0, "lost"
    live = chosen[chosen["won"] == 1]
    return float(live["price"].prod()) if len(live) else 1.0, "won" if len(live) == len(chosen) else "won (tie voided a leg)"


def game_table(path, first: int = 2010, last: int | None = None) -> pd.DataFrame:
    """One row per played game: walk-forward win chances (model, blend, market), closing prices, result."""
    games = load_games(path)
    last = last or int(games.loc[games["played"], "season"].max())
    elo_p, qb_p = tune_elo_params(games)
    df = build_features(games, None, elo_params=elo_p, qbelo_params=qb_p)
    models = default_models(include_gbm=False)
    preds = walk_forward(df, {k: models[k] for k in ("stats_lr", "blend_w")}, range(first, last + 1), verbose=False)
    preds = preds[preds["played"]]
    wide = preds.pivot_table(index="game_id", columns="model", values="p").rename(
        columns={"stats_lr": "model", "blend_w": "blend"})
    g = games.set_index("game_id").loc[wide.index]
    wide = wide.join(g[["season", "week", "game_type", "kickoff", "home_team", "away_team", "result",
                        "spread_line", "total_line", "home_moneyline", "away_moneyline"]])
    wide = wide.dropna(subset=["home_moneyline", "away_moneyline"])
    dh, da = decimal(wide["home_moneyline"]), decimal(wide["away_moneyline"])
    wide["market"] = (1 / dh) / (1 / dh + 1 / da)
    wide["dh"], wide["da"] = dh, da
    return wide


def week_legs(wk: pd.DataFrame) -> pd.DataFrame:
    """Both teams of every game in a week: game, label, side, price, won (NaN for a tie), chances."""
    base = []
    for gid, r in wk.iterrows():
        game = f"{r.away_team}@{r.home_team}"
        won_h = 1 if r.result > 0 else (0 if r.result < 0 else np.nan)
        base.append(dict(game=game, label=f"{r.home_team} to win", side="home", price=r.dh,
                         won=won_h, **{s: r[s] for s in SOURCES}))
        base.append(dict(game=game, label=f"{r.away_team} to win", side="away", price=r.da,
                         won=(1 - won_h) if won_h == won_h else np.nan, **{s: 1 - r[s] for s in SOURCES}))
    return pd.DataFrame(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=str(config.DATA_DIR / "games.csv"))
    ap.add_argument("--first", type=int, default=2010)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    ap.add_argument("--options", type=int, default=1, help="parlays per risk level per week (site shows 1 + 2 alternates)")
    args = ap.parse_args()
    t0 = time.time()
    wide = game_table(args.games, args.first, args.last)
    print(f"{len(wide)} games with closing moneylines, {wide['season'].min()}-{wide['season'].max()} "
          f"(models trained walk-forward; {time.time() - t0:.0f}s)")

    tiers = RISK_TIERS["ML"]
    rows = []
    for (season, week), wk in wide.groupby(["season", "week"]):
        base = week_legs(wk)
        for src in SOURCES:
            legs = base.assign(p_win=base[src])
            for tier, picks in pick_parlays(legs, tiers, n=args.options).items():
                for opt, ch in enumerate(picks, 1):
                    mult, status = settle(ch)
                    rows.append(dict(source=src, season=season, week=week, tier=tier, option=opt,
                                     legs=len(ch), price=float(ch["price"].prod()), p_all=float(ch["p_win"].prod()),
                                     p_vegas=float(ch["market"].prod()),
                                     status=status, stake=STAKE, payout=STAKE * mult,
                                     picks=" + ".join(ch["label"])))
    bets = pd.DataFrame(rows)
    bets["profit"] = bets["payout"] - bets["stake"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bets.to_csv(out / "parlay_backtest_bets.csv", index=False)

    top = bets[bets["option"] == 1]
    seasons = (top.groupby(["source", "tier", "season"])
                  .agg(parlays=("stake", "size"), hit=("status", lambda s: s.str.startswith("won").sum()),
                       staked=("stake", "sum"), profit=("profit", "sum"), expected_hit=("p_all", "sum"),
                       vegas_expected_hit=("p_vegas", "sum"))
                  .reset_index())
    seasons["roi"] = seasons["profit"] / seasons["staked"]
    seasons.to_csv(out / "parlay_backtest_seasons.csv", index=False)
    for src, label in SOURCES.items():
        t = seasons[seasons["source"] == src].pivot(index="season", columns="tier", values="profit")
        t = t[[n for n, _, _ in tiers]]
        t["All three"] = t.sum(axis=1)
        print(f"\n=== {label}: profit per season, $10 per parlay, top parlay of each risk level each week ===")
        print(t.round(0).astype(int).to_string())
        tot = top[top["source"] == src].groupby("tier").agg(
            parlays=("stake", "size"), hit=("status", lambda s: s.str.startswith("won").sum()),
            expected=("p_all", "sum"), staked=("stake", "sum"), profit=("profit", "sum"))
        tot["roi"] = (tot["profit"] / tot["staked"]).round(3)
        sub = top[top["source"] == src]
        tot["roi_if_vegas_right"] = (sub.groupby("tier").apply(lambda d: (d["p_vegas"] * d["price"]).mean() - 1)).round(3)
        print(tot.loc[[n for n, _, _ in tiers]].round(1).to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
