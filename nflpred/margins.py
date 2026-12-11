"""Discrete, key-number-aware distributions for the final home margin and the total.

A plain Normal(spread, 13.5) treats a 3-point and a 4-point margin almost alike, but NFL
games end on 3 about 15% of the time. We start from the Normal and re-weight each integer
margin by how often it actually occurs relative to what the Normal predicts, estimated
from history (observed count / expected count, symmetric in |margin|). This matters for
pricing spreads near 3 and 7, pushes on whole-number lines, and moneyline <-> spread
conversions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

M = np.arange(-70, 71)            # possible home margins
T = np.arange(0, 121)             # possible totals
MAX_K = 35                        # re-weight |margin| up to this; 1.0 beyond


def _normal_pmf(values, mean, sd):
    mean = np.atleast_1d(np.asarray(mean, float))[:, None]
    return norm.cdf(values + 0.5, mean, sd) - norm.cdf(values - 0.5, mean, sd)


def fit_margin_model(games: pd.DataFrame) -> dict:
    """Estimate margin SD, key-number multipliers and total SD from played games that
    have closing lines."""
    g = games[games["played"] & games["spread_line"].notna()]
    resid = (g["result"] - g["spread_line"]).to_numpy(float)
    sd = float(np.std(resid))
    expected = _normal_pmf(M, g["spread_line"].to_numpy(float), sd).sum(axis=0)
    observed = np.bincount((g["result"].to_numpy(int) - M[0]).clip(0, len(M) - 1), minlength=len(M))
    mult = np.ones(MAX_K + 1)
    for k in range(MAX_K + 1):
        idx = np.where(np.abs(M) == k)[0]
        mult[k] = (observed[idx].sum() + 1.0) / (expected[idx].sum() + 1.0)
    gt = g[g["total_line"].notna()]
    tsd = float(np.std(gt["total"] - gt["total_line"])) if len(gt) > 100 else 13.5
    return {"sd": sd, "mult": mult.tolist(), "total_sd": tsd, "n_games": int(len(g))}


DEFAULT_MODEL = {"sd": 13.5, "mult": [1.0] * (MAX_K + 1), "total_sd": 13.5, "n_games": 0}


def save_model(model: dict, path: Path):
    path.write_text(json.dumps(model, indent=1))


def load_model(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else DEFAULT_MODEL


def margin_pmf(mean, model: dict) -> np.ndarray:
    """P(home margin = m) for m in M; shape (n, len(M))."""
    base = _normal_pmf(M, mean, model["sd"])
    mult = np.ones(len(M))
    k = np.abs(M)
    m = np.asarray(model["mult"])
    mult[k <= MAX_K] = m[k[k <= MAX_K]]
    p = base * mult
    return p / p.sum(axis=1, keepdims=True)


def total_pmf(mean, model: dict) -> np.ndarray:
    p = _normal_pmf(T, mean, model["total_sd"])
    return p / p.sum(axis=1, keepdims=True)


def spread_probs(mean, line_home, model):
    """Home spread `line_home` (+ = home favored by that many, nflverse convention).
    Returns (P(home covers), P(push), P(away covers))."""
    pmf = margin_pmf(mean, model)
    L = np.atleast_1d(np.asarray(line_home, float))[:, None]
    win = (pmf * (M > L)).sum(axis=1)
    push = (pmf * (M == L)).sum(axis=1)
    return win, push, 1 - win - push


def moneyline_probs(mean, model):
    """(P(home wins), P(tie), P(away wins))."""
    return spread_probs(mean, 0.0, model)


def total_probs(mean, line, model):
    """(P(over), P(push), P(under))."""
    pmf = total_pmf(mean, model)
    L = np.atleast_1d(np.asarray(line, float))[:, None]
    over = (pmf * (T > L)).sum(axis=1)
    push = (pmf * (T == L)).sum(axis=1)
    return over, push, 1 - over - push


def _solve(fn, target, lo, hi, iters=60):
    """Find x with fn(x) == target for increasing fn (vectorized bisection)."""
    target = np.asarray(target, float)
    lo = np.full(target.shape, lo, float)
    hi = np.full(target.shape, hi, float)
    for _ in range(iters):
        mid = (lo + hi) / 2
        f = fn(mid)
        lo = np.where(f < target, mid, lo)
        hi = np.where(f >= target, mid, hi)
    return (lo + hi) / 2


def mean_from_spread(p_home_cover_novig, line_home, model):
    """Expected home margin implied by a no-vig cover probability at a given line
    (probability conditional on no push, as two-way prices are)."""
    line_home = np.asarray(line_home, float)

    def f(mu):
        w, _, l = spread_probs(mu, line_home, model)
        return w / (w + l)
    return _solve(f, p_home_cover_novig, -45, 45)


def mean_from_moneyline(p_home_novig, model):
    def f(mu):
        w, _, l = moneyline_probs(mu, model)
        return w / (w + l)
    return _solve(f, p_home_novig, -45, 45)


def mean_from_total(p_over_novig, line, model):
    line = np.asarray(line, float)

    def f(mu):
        o, _, u = total_probs(mu, line, model)
        return o / (o + u)
    return _solve(f, p_over_novig, 10, 100)
