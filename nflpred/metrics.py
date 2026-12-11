"""Evaluation metrics for winner, probability, margin, total and score predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate(df: pd.DataFrame) -> dict:
    """df columns: p, margin, total, pred_home_pts, pred_away_pts, real_home_pts,
    real_away_pts, result, total_actual, home_score, away_score, spread_line."""
    out = {"games": int(len(df))}
    d = df[df["result"] != 0]
    y = (d["result"] > 0).astype(float).to_numpy()
    p = np.clip(d["p"].to_numpy(float), 1e-6, 1 - 1e-6)
    pick_home = p >= 0.5
    out["accuracy"] = float(np.mean(pick_home == (y == 1)))
    out["brier"] = float(np.mean((p - y) ** 2))
    out["log_loss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    out["expected_acc_if_calibrated"] = float(np.mean(np.maximum(p, 1 - p)))

    if df["margin"].notna().any():
        e = df["result"] - df["margin"]
        out["margin_mae"] = float(e.abs().mean())
        out["margin_rmse"] = float(np.sqrt((e ** 2).mean()))
        # against the closing spread (only meaningful for models that don't use it)
        s = df["spread_line"]
        ok = s.notna() & df["margin"].notna() & (df["margin"] != s)
        pick = np.sign(df.loc[ok, "margin"] - s[ok])
        cover = np.sign(df.loc[ok, "result"] - s[ok])
        w, l = int((pick == cover).sum()), int(((pick == -cover) & (cover != 0)).sum())
        out["ats_w"], out["ats_l"] = w, l
        out["ats_pct"] = w / (w + l) if w + l else np.nan
    if df["total"].notna().any():
        out["total_mae"] = float((df["total_actual"] - df["total"]).abs().mean())
    if "pred_home_pts" in df and df["pred_home_pts"].notna().any():
        err = np.r_[(df["home_score"] - df["pred_home_pts"]).abs(), (df["away_score"] - df["pred_away_pts"]).abs()]
        out["team_pts_mae"] = float(np.nanmean(err))
    if "real_home_pts" in df and df["real_home_pts"].notna().any():
        err = np.r_[(df["home_score"] - df["real_home_pts"]).abs(), (df["away_score"] - df["real_away_pts"]).abs()]
        out["team_pts_mae_realistic"] = float(np.nanmean(err))
        out["exact_score_hits"] = int(((df["home_score"] == df["real_home_pts"]) &
                                       (df["away_score"] == df["real_away_pts"])).sum())
    return out


def calibration_table(df: pd.DataFrame, bins=10) -> pd.DataFrame:
    d = df[df["result"] != 0].copy()
    # probability of the predicted favorite, so bins run 50% -> 100%
    fav_p = np.maximum(d["p"], 1 - d["p"])
    fav_won = np.where(d["p"] >= 0.5, d["result"] > 0, d["result"] < 0)
    edges = np.linspace(0.5, 1.0, bins // 2 + 1)
    d["bin"] = pd.cut(fav_p, edges, include_lowest=True)
    d["fav_p"], d["fav_won"] = fav_p, fav_won.astype(float)
    return d.groupby("bin", observed=True).agg(games=("fav_won", "size"), predicted=("fav_p", "mean"),
                                               actual=("fav_won", "mean")).reset_index()


def paired_diff(d, cluster):
    """Mean of per-game differences with a 95% CI clustered (e.g. by week). Returns (mean, lo, hi)."""
    d = np.asarray(d, float)
    n = len(d)
    mean = d.mean()
    s = pd.Series(d - mean).groupby(np.asarray(cluster)).sum().to_numpy()
    G = len(s)
    se = np.sqrt(G / max(G - 1, 1) * (s ** 2).sum()) / n
    return mean, mean - 1.96 * se, mean + 1.96 * se


def verdict(lo, hi, lower_is_better=True):
    """HELPS / HURTS only when the whole 95% interval is on one side of zero."""
    if lower_is_better:
        return "HELPS" if hi < 0 else ("HURTS" if lo > 0 else "no clear effect")
    return "HELPS" if lo > 0 else ("HURTS" if hi < 0 else "no clear effect")
