"""Rolling, time-decayed, ridge-regularized team ratings (refit before every week).

Two rating systems share the same machinery:

* score_ratings  - points scored/allowed:  pts(team vs opp) = mu + off[team] + def[opp] + hfa*home
                   -> projected home/away points, margin and total (a score model on its own)
* epa_ratings    - same structure on EPA/play from play-by-play (offense, pass, rush)

Leakage control: the ratings used for week W of season S are fit only on games that
kicked off strictly before the first kickoff of that week.
Weights: 0.5 ** (weeks_ago / half_life) * carry ** (seasons_ago); ridge shrinks
off/def toward 0 (league average), which is what produces early-season regression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _slates(games: pd.DataFrame) -> pd.DataFrame:
    s = (games.groupby(["season", "week"], sort=False)["kickoff"].min()
         .reset_index().sort_values("kickoff").reset_index(drop=True))
    s["slate_idx"] = np.arange(len(s))
    return s


def _ridge(X, y, w, lam, pen):
    A = X.T @ (X * w[:, None]) + lam * np.diag(pen)
    b = X.T @ (w * y)
    return np.linalg.solve(A + 1e-9 * np.eye(len(pen)), b)


def _fit_rolling(rows: pd.DataFrame, games: pd.DataFrame, value_cols: list[str],
                 half_life: float, carry: float, lam: float, max_seasons: int = 3) -> dict:
    """rows: long format with columns slate_idx, season, team_i, opp_i, home, kickoff + value_cols.
    Returns {value_col: array (n_slates, 2*T+2)} of coefficients [mu, hfa, off..., def...]."""
    slates = _slates(games)
    teams = sorted(set(games["home_fr"]) | set(games["away_fr"]))
    T = len(teams)
    n_coef = 2 + 2 * T
    pen = np.r_[0.0, 0.0, np.ones(2 * T)]
    out = {c: np.full((len(slates), n_coef), np.nan) for c in value_cols}

    ti, oi = rows["team_i"].to_numpy(), rows["opp_i"].to_numpy()
    N = len(rows)
    X = np.zeros((N, n_coef))
    X[:, 0] = 1.0
    X[:, 1] = rows["home"].to_numpy()
    X[np.arange(N), 2 + ti] = 1.0
    X[np.arange(N), 2 + T + oi] = 1.0
    r_kick = rows["kickoff"].to_numpy()
    r_slate = rows["slate_idx"].to_numpy()
    r_season = rows["season"].to_numpy()
    vals = {c: rows[c].to_numpy(dtype=float) for c in value_cols}

    for _, sl in slates.iterrows():
        m = (r_kick < np.datetime64(sl["kickoff"])) & (r_season >= sl["season"] - max_seasons)
        if m.sum() < 40:
            continue
        w = 0.5 ** ((sl["slate_idx"] - r_slate[m]) / half_life) * carry ** (sl["season"] - r_season[m])
        for c in value_cols:
            v = vals[c][m]
            ok = ~np.isnan(v)
            if ok.sum() < 40:
                continue
            out[c][sl["slate_idx"]] = _ridge(X[m][ok], v[ok], w[ok], lam, pen)
    return {"coef": out, "slates": slates, "teams": teams}


def _lookup(games: pd.DataFrame, fit: dict, col: str) -> pd.DataFrame:
    """Map fitted coefficients back to each game (home/away off/def + mu + hfa)."""
    slates, teams, coef = fit["slates"], fit["teams"], fit["coef"][col]
    T = len(teams)
    tix = {t: i for i, t in enumerate(teams)}
    sidx = games.merge(slates[["season", "week", "slate_idx"]], on=["season", "week"], how="left")["slate_idx"].to_numpy()
    C = coef[sidx]
    hi = games["home_fr"].map(tix).to_numpy()
    ai = games["away_fr"].map(tix).to_numpy()
    r = np.arange(len(games))
    return pd.DataFrame({
        "mu": C[:, 0], "hfa": C[:, 1],
        "off_h": C[r, 2 + hi], "def_h": C[r, 2 + T + hi],
        "off_a": C[r, 2 + ai], "def_a": C[r, 2 + T + ai],
    }, index=games.index)


def _long_from_games(games: pd.DataFrame, slates: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    tix = {t: i for i, t in enumerate(teams)}
    g = games[games["played"]].merge(slates[["season", "week", "slate_idx"]], on=["season", "week"])
    home = pd.DataFrame({"team_i": g["home_fr"].map(tix), "opp_i": g["away_fr"].map(tix),
                         "home": 1 - g["neutral"], "pts": g["home_score"]})
    away = pd.DataFrame({"team_i": g["away_fr"].map(tix), "opp_i": g["home_fr"].map(tix),
                         "home": 0, "pts": g["away_score"]})
    common = g[["slate_idx", "season", "kickoff", "game_id"]]
    return pd.concat([pd.concat([common, home], axis=1), pd.concat([common, away], axis=1)],
                     ignore_index=True)


def score_ratings(games: pd.DataFrame, half_life: float = 12.0, carry: float = 0.6,
                  lam: float = 4.0) -> pd.DataFrame:
    slates = _slates(games)
    teams = sorted(set(games["home_fr"]) | set(games["away_fr"]))
    rows = _long_from_games(games, slates, teams)
    fit = _fit_rolling(rows, games, ["pts"], half_life, carry, lam)
    c = _lookup(games, fit, "pts")
    out = pd.DataFrame(index=games.index)
    hfa = c["hfa"] * (1 - games["neutral"])
    out["sr_home_pts"] = c["mu"] + c["off_h"] + c["def_a"] + hfa
    out["sr_away_pts"] = c["mu"] + c["off_a"] + c["def_h"]
    out["sr_margin"] = out["sr_home_pts"] - out["sr_away_pts"]
    out["sr_total"] = out["sr_home_pts"] + out["sr_away_pts"]
    out["sr_net_diff"] = (c["off_h"] - c["def_h"]) - (c["off_a"] - c["def_a"])
    return out


def epa_ratings(games: pd.DataFrame, team_games: pd.DataFrame, half_life: float = 10.0,
                carry: float = 0.5, lam: float = 6.0) -> pd.DataFrame:
    """Opponent-adjusted offense/defense ratings on per-play stats from play-by-play: EPA (overall,
    pass, rush, early downs, non-garbage-time), success rate, explosive-play rate, turnover rate,
    CPOE, pass rate over expected and points per drive."""
    slates = _slates(games)
    teams = sorted(set(games["home_fr"]) | set(games["away_fr"]))
    tix = {t: i for i, t in enumerate(teams)}
    g = games[games["played"]][["game_id", "season", "week", "kickoff", "home_fr", "away_fr", "neutral"]]
    g = g.merge(slates[["season", "week", "slate_idx"]], on=["season", "week"])
    tg = team_games.copy()
    if "team_fr" not in tg:
        from .teams import franchise
        tg["team_fr"] = tg["team"].map(franchise)
    tg = tg.merge(g, on="game_id", how="inner", suffixes=("", "_g"))
    if "season_g" in tg:
        tg["season"] = tg["season_g"]
    is_home = tg["team_fr"] == tg["home_fr"]
    tg["opp_fr"] = np.where(is_home, tg["away_fr"], tg["home_fr"])
    tg["team_i"] = tg["team_fr"].map(tix)
    tg["opp_i"] = tg["opp_fr"].map(tix)
    tg["home"] = (is_home & (tg["neutral"] == 0)).astype(int)
    tg = tg.dropna(subset=["team_i", "opp_i"])
    tg["team_i"] = tg["team_i"].astype(int)
    tg["opp_i"] = tg["opp_i"].astype(int)
    cols = [c for c in ["off_epa", "off_pass_epa", "off_rush_epa", "off_sr", "off_early_epa", "off_explosive",
                        "off_turnover", "off_cpoe", "off_proe", "off_ppd", "off_neutral_epa", "off_st_epa",
                        "off_sack_rate", "off_penalty_yds", "off_go_rate", "off_drives", "off_plays"]
            if c in tg and tg[c].notna().mean() > 0.3]
    fit = _fit_rolling(tg, games, cols, half_life, carry, lam)
    out = pd.DataFrame(index=games.index)
    names = {"off_epa": "epa_net_diff", "off_pass_epa": "pass_epa_net_diff",
             "off_rush_epa": "rush_epa_net_diff", "off_sr": "success_net_diff",
             "off_early_epa": "early_epa_net_diff", "off_explosive": "explosive_net_diff",
             "off_turnover": "turnover_net_diff", "off_cpoe": "cpoe_net_diff", "off_proe": "proe_net_diff",
             "off_ppd": "ppd_net_diff", "off_neutral_epa": "neutral_epa_net_diff",
             "off_st_epa": "st_epa_net_diff", "off_sack_rate": "sack_rate_net_diff",
             "off_penalty_yds": "penalty_net_diff", "off_go_rate": "go_rate_net_diff",
             "off_drives": "drives_net_diff", "off_plays": "plays_net_diff"}
    sums = {"off_drives": "drives_sum", "off_plays": "plays_sum", "off_ppd": "ppd_sum", "off_proe": "proe_sum",
            "off_explosive": "explosive_sum"}   # both teams' projected volume/efficiency: for totals
    for c in cols:
        k = _lookup(games, fit, c)
        out[names[c]] = (k["off_h"] - k["def_h"]) - (k["off_a"] - k["def_a"])
        if c == "off_epa":
            out["epa_off_sum"] = k["off_h"] + k["def_a"] + k["off_a"] + k["def_h"]
        if c in sums:
            out[sums[c]] = k["off_h"] + k["def_a"] + k["off_a"] + k["def_h"]
    return out


def qb_epa_ratings(games: pd.DataFrame, team_games: pd.DataFrame, half_life_starts: float = 16.0,
                   prior_n: float = 120.0, prior_rookie: float = -0.08) -> pd.DataFrame:
    """Shrunk, recency-weighted EPA per dropback for each game's scheduled starting QB,
    using only that QB's earlier games. A QB with no history gets `prior_rookie`."""
    tg = team_games.dropna(subset=["pbp_qb_id"]).merge(
        games[["game_id", "kickoff"]], on="game_id", how="inner").sort_values("kickoff")
    hist: dict = {}   # qb -> list of (kickoff, dropbacks, epa_sum)
    for q, kick, n, e in zip(tg["pbp_qb_id"], tg["kickoff"], tg["qb_dropbacks"], tg["qb_epa_db"]):
        hist.setdefault(q, []).append((np.datetime64(kick), n, n * e))
    hist = {q: (np.array([h[0] for h in v]), np.array([h[1] for h in v], float),
                np.array([h[2] for h in v], float)) for q, v in hist.items()}

    def rating(q, kick):
        if q is None or (isinstance(q, float) and np.isnan(q)) or q not in hist:
            return prior_rookie, 0.0
        k, n, e = hist[q]
        m = k < np.datetime64(kick)
        if not m.any():
            return prior_rookie, 0.0
        age = np.arange(m.sum())[::-1]  # starts ago
        w = 0.5 ** (age / half_life_starts)
        num = (w * e[m]).sum() + prior_n * prior_rookie
        den = (w * n[m]).sum() + prior_n
        return num / den, n[m].sum()

    hq = [rating(q, k) for q, k in zip(games["home_qb"], games["kickoff"])]
    aq = [rating(q, k) for q, k in zip(games["away_qb"], games["kickoff"])]
    out = pd.DataFrame(index=games.index)
    out["qb_epa_home"] = [x[0] for x in hq]
    out["qb_epa_away"] = [x[0] for x in aq]
    out["qb_epa_diff"] = out["qb_epa_home"] - out["qb_epa_away"]
    return out
