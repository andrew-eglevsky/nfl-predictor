"""Turn (expected margin, expected total) into score predictions.

expected score:   home = (total + margin) / 2,  away = (total - margin) / 2
                  -> minimizes squared error, but gives unrealistic numbers like 23.6-20.1.
realistic score:  the most "football-like" scoreline near the expected score, trading off
                  squared distance against how often each team score actually occurs
                  (17, 20, 24, 27 are common; 5, 8, 11 are rare), and keeping the predicted
                  winner. This is what you'd write on a picks sheet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_PTS = 70


def team_score_pmf(games: pd.DataFrame) -> np.ndarray:
    """Empirical distribution of single-team scores (add-one smoothed)."""
    g = games[games["played"]]
    s = np.r_[g["home_score"].to_numpy(), g["away_score"].to_numpy()].astype(int)
    counts = np.bincount(np.clip(s, 0, MAX_PTS), minlength=MAX_PTS + 1).astype(float) + 1.0
    return counts / counts.sum()


def expected_scores(margin, total):
    margin, total = np.asarray(margin, float), np.asarray(total, float)
    return (total + margin) / 2.0, (total - margin) / 2.0


def realistic_scores(exp_home, exp_away, pmf: np.ndarray, lam: float = 2.0):
    """Vectorized: returns (home_pts, away_pts) integer arrays."""
    eh, ea = np.asarray(exp_home, float), np.asarray(exp_away, float)
    pts = np.arange(MAX_PTS + 1)
    logf = np.log(pmf)
    H, A = np.meshgrid(pts, pts, indexing="ij")          # (P, P)
    prior = -lam * (logf[H] + logf[A])                     # (P, P)
    home_wins = H > A
    away_wins = H < A
    out_h = np.full(len(eh), np.nan)
    out_a = np.full(len(eh), np.nan)
    for start in range(0, len(eh), 500):
        sl = slice(start, start + 500)
        e_h, e_a = eh[sl, None, None], ea[sl, None, None]
        cost = (H - e_h) ** 2 + (A - e_a) ** 2 + prior     # (n, P, P)
        pick_home = (e_h >= e_a)[:, 0, 0]
        allowed = np.where(pick_home[:, None, None], home_wins, away_wins)
        cost = np.where(allowed, cost, np.inf)
        bad = ~np.isfinite(e_h[:, 0, 0]) | ~np.isfinite(e_a[:, 0, 0])
        flat = cost.reshape(cost.shape[0], -1).argmin(axis=1)
        h, a = np.unravel_index(flat, H.shape)
        h, a = h.astype(float), a.astype(float)
        h[bad], a[bad] = np.nan, np.nan
        out_h[sl], out_a[sl] = h, a
    return out_h, out_a
