"""Walk-forward (season-by-season, out-of-sample) backtest.

For each test season S:
    train every model on played games from `train_start` .. S-1
    predict every game of season S
Features themselves are computed online (each game sees only earlier games), so the
only thing "learned" from the past is the model coefficients. Nothing from season S is
used to fit the models that predict season S.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .elo import tune_elo
from .metrics import calibration_table, evaluate
from .scores import expected_scores, realistic_scores, team_score_pmf

KEEP = ["game_id", "season", "week", "game_type", "gameday", "home_team", "away_team",
        "home_score", "away_score", "result", "spread_line", "total_line", "played"]


def tune_elo_params(games: pd.DataFrame, tune_seasons=(2002, 2009), verbose=False) -> tuple[dict, dict]:
    """Tune team-Elo then QB-Elo parameters on a fixed early window (default 2002-2009,
    with 1999-2001 as burn-in). Test seasons start after this window."""
    mask = games["season"].between(*tune_seasons).to_numpy()
    team_grid = {"k": [12, 16, 20, 24, 28], "hfa": [30, 45, 60, 75],
                 "revert": [0.2, 1 / 3, 0.45, 0.6], "rest_bye": [0, 25]}
    team, s1 = tune_elo(games, mask, team_grid)
    qb_grid = {"qb_share": [0.1, 0.2, 0.35, 0.5], "qb_new_prior": [-20, -50, -80, -110],
               "qb_revert": [0.1, 0.3]}
    qb, s2 = tune_elo(games, mask, qb_grid, fixed=team)
    qb_only = {k: qb[k] for k in qb_grid}
    if verbose:
        print(f"Elo tuned (Brier {s1:.4f}): {team}\nQB-Elo tuned (Brier {s2:.4f}): {qb_only}")
    return team, qb_only


def walk_forward(df: pd.DataFrame, models: dict, test_seasons, train_start: int = 2002,
                 lam_score: float = 2.0, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for S in test_seasons:
        train = df[(df["season"] >= train_start) & (df["season"] < S) & df["played"]]
        test = df[df["season"] == S]
        if test.empty:
            continue
        pmf = team_score_pmf(train)
        for name, factory in models.items():
            model = factory().fit(train)
            pr = model.predict(test)
            out = test[KEEP].copy()
            out["model"] = name
            out["p"] = pr["p"].to_numpy()
            out["margin"] = pr["margin"].to_numpy()
            out["total"] = pr["total"].to_numpy()
            eh, ea = expected_scores(out["margin"], out["total"])
            out["pred_home_pts"], out["pred_away_pts"] = eh, ea
            rh, ra = realistic_scores(eh, ea, pmf, lam=lam_score)
            out["real_home_pts"], out["real_away_pts"] = rh, ra
            rows.append(out)
        if verbose:
            print(f"  season {S}: trained on {train['season'].min()}-{S - 1} ({len(train)} games)")
    preds = pd.concat(rows, ignore_index=True)
    preds["total_actual"] = preds["home_score"] + preds["away_score"]
    return preds


def common_games(preds: pd.DataFrame) -> pd.DataFrame:
    """Restrict to played games where every model produced a probability."""
    played = preds[preds["played"]]
    ok = played.groupby("game_id")["p"].apply(lambda s: s.notna().all())
    n_models = played["model"].nunique()
    full = played.groupby("game_id")["model"].nunique() == n_models
    keep = ok[ok].index.intersection(full[full].index)
    return played[played["game_id"].isin(keep)]


def summarize(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    c = common_games(preds)
    overall = pd.DataFrame({m: evaluate(g) for m, g in c.groupby("model")}).T
    per_season = (c.assign(correct=lambda d: np.where(d["result"] == 0, np.nan,
                                                      ((d["p"] >= 0.5) == (d["result"] > 0)).astype(float)))
                    .pivot_table(index="season", columns="model", values="correct", aggfunc="mean"))
    calib = pd.concat({m: calibration_table(g) for m, g in c.groupby("model")}, names=["model"])
    order = ["home", "elo", "qbelo", "stats_lr", "stats_gbm", "market", "blend_lr", "blend_w"]
    overall = overall.loc[[m for m in order if m in overall.index]]
    per_season = per_season[[m for m in order if m in per_season.columns]]
    return overall, per_season, calib.reset_index(level=0)
