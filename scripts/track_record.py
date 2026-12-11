#!/usr/bin/env python3
"""Rebuild the site's track record (assets/track_record.csv) and print the numbers for nflpred/track.py.

    python3 scripts/track_record.py --games data/games.csv

One consistent run: per-season units for the site's picks (3 sources, by risk level), boosted best value
(30%, 3+ legs) by risk level, and the Wong teaser. Writes assets/track_record.csv."""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from parlay_backtest import STAKE, game_table, pick_parlays, settle, week_legs
from parlay_lab import teaser_legs, teaser_season
from nflpred.suggest import RISK_TIERS
ap = argparse.ArgumentParser(); ap.add_argument("--games", default=str(ROOT / "data" / "games.csv")); args = ap.parse_args()
wide = game_table(args.games, first=2010)
rows = []
for (s, w), wk in wide.groupby(["season", "week"]):
    base = week_legs(wk)
    for src in ["model", "blend", "market"]:
        for tier, ps in pick_parlays(base.assign(p_win=base[src]), RISK_TIERS["ML"]).items():
            for ch in ps[:1]:
                mult, st_ = settle(ch)
                rows.append(dict(kind=src, season=s, tier=tier, u=(mult if st_.startswith("won") else 0.0) - 1, exp=np.nan))
    legs = base.assign(p_win=base["market"])
    for name, lo, hi in RISK_TIERS["ML"]:
        for tier, ps in pick_parlays(legs, [(name, lo, hi)], objective="ev", boost=0.30, min_legs=3, pool_by="leg_ev").items():
            for ch in ps[:1]:
                pr, pf = float(ch["price"].prod()), float(ch["market"].prod())
                bp = 1 + (pr - 1) * 1.3
                if pf * bp <= 1:
                    continue
                mult, st_ = settle(ch)
                rows.append(dict(kind="boost30", season=s, tier=name,
                                 u=(1 + (mult - 1) * 1.3 if st_.startswith("won") else 0.0) - 1, exp=pf * bp - 1))
B = pd.DataFrame(rows)
ts = teaser_season(teaser_legs(wide).query("1.5 <= line <= 2.5"), 1 + 100 / 120)
nseason = B["season"].nunique()
tab = B[B.kind != "boost30"].pivot_table(index="season", columns="kind", values="u", aggfunc="sum").add_prefix("nb_")
bt = B[B.kind == "boost30"].pivot_table(index="season", columns="tier", values="u", aggfunc="sum")
tab = tab.join(bt.rename(columns={"Safer": "boost_safer", "Balanced": "boost_bal", "Long Shot": "boost_long"}))
tab["teaser"] = ts.groupby("season")["profit"].sum() / STAKE
tab = tab.fillna(0).round(1)
tab.index.name = "season"
tab.reset_index().to_csv(ROOT / "assets" / "track_record.csv", index=False)
summ = {"seasons": int(nseason), "first": int(B.season.min()), "last": int(B.season.max())}
for (k, tier), d in B.groupby(["kind", "tier"]):
    ps = d.groupby("season").u.sum().reindex(sorted(B.season.unique()), fill_value=0)
    e = dict(per_season=round(ps.sum() / nseason, 1), up=int((ps > 0).sum()), roi=round(d.u.mean(), 3),
             worst=round(ps.min(), 1), n=len(d))
    if k == "boost30":
        e["expected"] = round(d.exp.sum() / nseason, 1)
    summ.setdefault(k, {})[tier] = e
summ["roi_all"] = {k: round(d.u.mean(), 3) for k, d in B[B.kind != "boost30"].groupby("kind")}
summ["teaser"] = dict(per_season=round(ts.profit.sum() / STAKE / nseason, 1), up=int((tab.teaser > 0).sum()),
                      roi=round(ts.profit.sum() / (STAKE * len(ts)), 3), n=len(ts))
print(tab.to_string()); print(json.dumps(summ, indent=1))
print("totals:", tab.sum().round(1).to_dict())
