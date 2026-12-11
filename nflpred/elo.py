"""Elo ratings, 538-style, with an optional quarterback component ("QB-Elo").

Team strength on game day = franchise rating + rating of the QB who starts.
After each game the Elo shift is split: (1 - qb_share) to the franchise, qb_share to
the starting QB. QB ratings travel with the player (e.g. a QB changing teams) and a QB
with no starts begins at `qb_new_prior` (below an average starter), so a backup starting
in place of an established QB lowers the team's rating automatically.

Core formulas (FiveThirtyEight NFL Elo, 2014):
    P(home win)  = 1 / (1 + 10^(-diff/400)),   diff = Elo_h - Elo_a + HFA (+ adjustments)
    spread       = diff / 25
    MOV mult     = ln(|PD| + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
    update       = K * MOV mult * (actual - expected)
    preseason    = regress 1/3 toward the mean
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import ELO_DEFAULTS


class Elo:
    def __init__(self, **params):
        self.p = {**ELO_DEFAULTS, **params}
        self.team: dict = {}
        self.qb: dict = {}
        self.qb_starts: dict = defaultdict(int)
        self.last_qb: dict = {}

    # ------------------------------------------------------------------ helpers
    def _team(self, t):
        return self.team.setdefault(t, self.p["mean"])

    def _qb(self, q):
        if self.p["qb_share"] <= 0 or q is None or (isinstance(q, float) and math.isnan(q)):
            return 0.0
        return self.qb.setdefault(q, self.p["qb_new_prior"])

    def _new_season(self):
        m, r = self.p["mean"], self.p["revert"]
        for t in self.team:
            self.team[t] = m + (1 - r) * (self.team[t] - m)
        for q in self.qb:
            self.qb[q] *= (1 - self.p["qb_revert"])

    # ------------------------------------------------------------------ main loop
    def run(self, games: pd.DataFrame, qb_overrides: dict | None = None) -> pd.DataFrame:
        """Process games in chronological order. Returns strictly pre-game ratings for
        every row (played or not); ratings are updated only after played games."""
        p = self.p
        qb_overrides = qb_overrides or {}
        g = games
        n = len(g)
        out = {k: np.full(n, np.nan) for k in
               ["elo_home", "elo_away", "qb_home", "qb_away", "elo_diff", "elo_prob",
                "elo_spread", "qb_home_starts", "qb_away_starts", "qb_home_change", "qb_away_change"]}

        cols = [g[c].to_numpy() for c in ["season", "home_fr", "away_fr", "home_qb", "away_qb",
                                          "home_score", "away_score", "neutral", "playoff",
                                          "home_rest", "away_rest"]]
        cur_season = None
        for i, (season, h, a, hq, aq, hs, as_, neu, po, hr, ar) in enumerate(zip(*cols)):
            if season != cur_season:
                if cur_season is not None:
                    self._new_season()
                cur_season = season
            played = not (pd.isna(hs) or pd.isna(as_))
            # starting QBs: known starter, else override, else last known starter
            hq = qb_overrides.get(h, hq if not pd.isna(hq) else self.last_qb.get(h))
            aq = qb_overrides.get(a, aq if not pd.isna(aq) else self.last_qb.get(a))

            th, ta = self._team(h), self._team(a)
            qh, qa = self._qb(hq), self._qb(aq)
            hfa = 0.0 if neu else p["hfa"]
            bye = p["rest_bye"] * (float(hr >= 12) - float(ar >= 12))
            diff = (th + qh) - (ta + qa) + hfa + bye
            prob = 1.0 / (1.0 + 10 ** (-diff / 400.0))

            out["elo_home"][i], out["elo_away"][i] = th, ta
            out["qb_home"][i], out["qb_away"][i] = qh, qa
            out["elo_diff"][i], out["elo_prob"][i] = diff, prob
            out["elo_spread"][i] = diff / p["elo_per_point"]
            out["qb_home_starts"][i] = self.qb_starts.get(hq, 0) if hq is not None else np.nan
            out["qb_away_starts"][i] = self.qb_starts.get(aq, 0) if aq is not None else np.nan
            out["qb_home_change"][i] = float(h in self.last_qb and hq is not None and hq != self.last_qb[h])
            out["qb_away_change"][i] = float(a in self.last_qb and aq is not None and aq != self.last_qb[a])

            if not played:
                continue
            margin = hs - as_
            if margin > 0:
                s, wdiff = 1.0, diff
            elif margin < 0:
                s, wdiff = 0.0, -diff
            else:
                s, wdiff = 0.5, 0.0
            mult = math.log(abs(margin) + 1) * 2.2 / (wdiff * 0.001 + 2.2) if margin != 0 else 1.0
            shift = p["k"] * mult * (s - prob) * (p["playoff_mult"] if po else 1.0)
            w = p["qb_share"] if p["qb_share"] > 0 else 0.0
            self.team[h] = th + (1 - w) * shift
            self.team[a] = ta - (1 - w) * shift
            if w > 0:
                if hq is not None:
                    self.qb[hq] = qh + w * shift
                if aq is not None:
                    self.qb[aq] = qa - w * shift
            for t, q in ((h, hq), (a, aq)):
                if q is not None:
                    self.qb_starts[q] += 1
                    self.last_qb[t] = q
        return pd.DataFrame(out, index=g.index)


# ---------------------------------------------------------------------- tuning

def elo_score(games: pd.DataFrame, eval_mask: np.ndarray, metric: str = "brier", **params) -> float:
    pre = Elo(**params).run(games)
    m = eval_mask & games["played"].to_numpy() & (games["result"].to_numpy() != 0)
    y = (games["result"].to_numpy()[m] > 0).astype(float)
    pr = np.clip(pre["elo_prob"].to_numpy()[m], 1e-6, 1 - 1e-6)
    if metric == "logloss":
        return float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr)))
    return float(np.mean((pr - y) ** 2))


def tune_elo(games: pd.DataFrame, eval_mask: np.ndarray, grid: dict, fixed: dict | None = None,
             verbose: bool = False) -> tuple[dict, float]:
    """Exhaustive grid search over Elo parameters, scored only on games in eval_mask.
    Games before the mask still run (burn-in) so ratings are warmed up."""
    fixed = fixed or {}
    keys = list(grid)
    best, best_s = None, float("inf")
    for combo in itertools.product(*[grid[k] for k in keys]):
        params = {**fixed, **dict(zip(keys, combo))}
        s = elo_score(games, eval_mask, **params)
        if verbose:
            print(params, round(s, 5))
        if s < best_s:
            best, best_s = params, s
    return best, best_s
