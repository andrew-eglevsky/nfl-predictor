"""Weekly picks as a reusable function (used by scripts/predict_week.py and app.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .backtest import tune_elo_params
from .features import build_features
from .models import default_models
from .scores import expected_scores, realistic_scores, team_score_pmf


def next_week(games: pd.DataFrame) -> tuple[int, int] | None:
    """Season and week of the next unplayed games (skips old cancelled games)."""
    last_played = games.loc[games["played"], "kickoff"].max()
    up = games[~games["played"] & (games["kickoff"] > last_played - pd.Timedelta(days=4))]
    if up.empty:
        return None
    season = int(up.iloc[0]["season"])
    return season, int(up[up["season"] == season].iloc[0]["week"])


def elo_params(games: pd.DataFrame, out_dir: Path = config.OUTPUT_DIR) -> tuple[dict, dict]:
    pfile = Path(out_dir) / "params.json"
    if pfile.exists():
        p = json.loads(pfile.read_text())
        return p["elo"], p["qbelo"]
    elo_p, qb_p = tune_elo_params(games)
    pfile.parent.mkdir(parents=True, exist_ok=True)
    pfile.write_text(json.dumps({"elo": elo_p, "qbelo": qb_p}, indent=2))
    return elo_p, qb_p


def weekly_picks(games: pd.DataFrame, season: int, week: int, team_games: pd.DataFrame | None = None,
                 qb_overrides: dict | None = None, params: tuple[dict, dict] | None = None) -> tuple[pd.DataFrame, int]:
    """Pick, win probability, projected margin/total/score for every game of season/week.
    Returns (table, number of training games)."""
    target = (games["season"] == season) & (games["week"] == week)
    if not target.any():
        raise ValueError(f"No games found for {season} week {week}.")
    elo_p, qb_p = params or elo_params(games)
    df = build_features(games, team_games, elo_params=elo_p, qbelo_params=qb_p, qb_overrides=qb_overrides)
    first_kick = df.loc[target, "kickoff"].min()
    train = df[(df["season"] >= 2002) & df["played"] & (df["kickoff"] < first_kick)]
    test = df[target]
    pmf = team_score_pmf(train)
    factories = default_models(include_gbm=False)
    preds = {name: factories[name]().fit(train).predict(test) for name in ["market", "stats_lr", "blend_w"]}
    best = preds["blend_w"]
    eh, ea = expected_scores(best["margin"], best["total"])
    rh, ra = realistic_scores(eh, ea, pmf)
    st_ = preds["stats_lr"]                     # stats only: no betting-market inputs at all
    sh, sa = realistic_scores(*expected_scores(st_["margin"], st_["total"]), pmf)
    win_prob = np.maximum(best["p"], 1 - best["p"])
    res = pd.DataFrame({
        "game_id": test["game_id"],
        "kickoff": test["kickoff"],
        "away": test["away_team"], "home": test["home_team"],
        "pick": np.where(best["p"] >= 0.5, test["home_team"], test["away_team"]),
        "win_prob": np.round(win_prob, 3),
        "home_win_prob": np.round(best["p"].to_numpy(float), 3),
        "away_win_prob": np.round(1 - best["p"].to_numpy(float), 3),
        "home_margin": best["margin"].round(1),
        "total": best["total"].round(1),
        "score": [f"{a} {int(y)} - {h} {int(x)}" if np.isfinite(x) else ""
                  for a, h, x, y in zip(test["away_team"], test["home_team"], rh, ra)],
        "exp_score": [f"{y:.1f}-{x:.1f}" for x, y in zip(eh, ea)],
        "mkt_spread": test["spread_line"], "mkt_total": test["total_line"],
        "stats_margin": preds["stats_lr"]["margin"].round(1),
        "stats_total": preds["stats_lr"]["total"].round(1),
        "stats_home_win_prob": np.round(preds["stats_lr"]["p"].to_numpy(float), 3),
        "stats_home_pts": sh, "stats_away_pts": sa,
        "edge": (preds["stats_lr"]["margin"] - test["spread_line"]).round(1),
        "home_qb": test["home_qb_name"].fillna(test["home_qb"]) if "home_qb_name" in test else test["home_qb"],
        "away_qb": test["away_qb_name"].fillna(test["away_qb"]) if "away_qb_name" in test else test["away_qb"],
        "actual": [f"{int(a)}-{int(h)}" if pd.notna(h) else "" for a, h in zip(test["away_score"], test["home_score"])],
    })
    # how often picks in each band were right in the 2010-2026 backtest (blend_w)
    res["confidence"] = pd.cut(res["win_prob"], [0, 0.6, 0.7, 0.75, 1.0],
                               labels=["Toss-up (~56%)", "Lean (~68%)", "Strong (~75%)", "Best (~86%)"]).astype(str)
    return res, len(train)
