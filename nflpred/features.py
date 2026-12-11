"""Build one row of strictly pre-game features per game (home-minus-away convention)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .elo import Elo
from .ratings import epa_ratings, qb_epa_ratings, score_ratings
from .teams import haversine_km, tz_offset


def american_to_prob(ml: pd.Series) -> pd.Series:
    ml = pd.to_numeric(ml, errors="coerce")
    return pd.Series(np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0)), index=ml.index)


def market_prob(games: pd.DataFrame, sd: float = config.MARGIN_SD) -> pd.Series:
    """No-vig home win probability from moneylines; falls back to Normal(spread, sd)."""
    ph = american_to_prob(games["home_moneyline"])
    pa = american_to_prob(games["away_moneyline"])
    devig = ph / (ph + pa)
    from_spread = pd.Series(norm.cdf(games["spread_line"] / sd), index=games.index)
    return devig.where(devig.notna(), from_spread)


def fill_starting_qbs(games: pd.DataFrame, overrides: dict | None = None) -> pd.DataFrame:
    """For unplayed games with no listed starter, assume the team's most recent starter.
    `overrides` = {franchise: qb_id} applies to all unplayed games of that team."""
    g = games.copy()
    overrides = overrides or {}
    last = {}
    for i, h, a, hq, aq, played in zip(g.index, g["home_fr"], g["away_fr"], g["home_qb"],
                                        g["away_qb"], g["played"]):
        if not played:
            if h in overrides:
                g.at[i, "home_qb"] = overrides[h]
            elif pd.isna(hq) and h in last:
                g.at[i, "home_qb"] = last[h]
            if a in overrides:
                g.at[i, "away_qb"] = overrides[a]
            elif pd.isna(aq) and a in last:
                g.at[i, "away_qb"] = last[a]
        else:
            if not pd.isna(hq):
                last[h] = hq
            if not pd.isna(aq):
                last[a] = aq
    return g


def situational(games: pd.DataFrame) -> pd.DataFrame:
    g = games
    out = pd.DataFrame(index=g.index)
    out["rest_diff"] = (g["home_rest"] - g["away_rest"]).clip(-7, 7)
    out["home_bye"] = (g["home_rest"] >= 12).astype(int)
    out["away_bye"] = (g["away_rest"] >= 12).astype(int)
    out["home_short"] = (g["home_rest"] <= 5).astype(int)
    out["away_short"] = (g["away_rest"] <= 5).astype(int)
    travel = [0.0 if n else haversine_km(a, h) for a, h, n in zip(g["away_team"], g["home_team"], g["neutral"])]
    out["travel_1000km"] = np.array(travel) / 1000.0
    tz = [0 if n else tz_offset(h) - tz_offset(a) for a, h, n in zip(g["away_team"], g["home_team"], g["neutral"])]
    out["tz_shift"] = tz  # >0: away team travelled east
    hour = g["kickoff"].dt.hour.fillna(13)
    # West-coast team playing a 1pm ET kickoff in the Eastern time zone ("body clock" game)
    out["west_early_east"] = ((np.array(tz) >= 2) & (hour <= 13)).astype(int)
    out["neutral"] = g["neutral"]
    out["div_game"] = g["div_game"]
    out["playoff"] = g["playoff"]
    wind = g["wind"].where(g["indoors"] == 0, 0.0)
    out["wind"] = wind.fillna(8.0).clip(0, 40)  # constant fill: no peeking at other games
    temp = g["temp"].where(g["indoors"] == 0, 70.0)
    out["cold"] = (temp.fillna(55.0) <= 32).astype(int)
    out["indoors"] = g["indoors"]
    out["season_c"] = g["season"] - 2015  # slow drift (scoring environment, HFA decline)
    return out


def build_features(games: pd.DataFrame, team_games: pd.DataFrame | None = None,
                   elo_params: dict | None = None, qbelo_params: dict | None = None,
                   score_params: dict | None = None, qb_overrides: dict | None = None) -> pd.DataFrame:
    g = fill_starting_qbs(games, qb_overrides)
    feats = [g]

    elo = Elo(**(elo_params or {})).run(g)
    feats.append(elo[["elo_diff", "elo_prob", "elo_spread"]])

    qp = {**(elo_params or {}), **(qbelo_params or {"qb_share": 0.3})}
    qelo = Elo(**qp).run(g)
    q = qelo[["elo_diff", "elo_prob", "elo_spread", "qb_home", "qb_away", "qb_home_starts",
              "qb_away_starts", "qb_home_change", "qb_away_change"]].add_prefix("qbelo_")
    q["qb_elo_diff"] = q["qbelo_qb_home"] - q["qbelo_qb_away"]
    q["qb_change_diff"] = q["qbelo_qb_home_change"] - q["qbelo_qb_away_change"]
    q["qb_rookie_diff"] = (q["qbelo_qb_home_starts"].fillna(0) < 8).astype(int) - \
                          (q["qbelo_qb_away_starts"].fillna(0) < 8).astype(int)
    feats.append(q)

    feats.append(score_ratings(g, **(score_params or {})))
    if team_games is not None and len(team_games):
        feats.append(epa_ratings(g, team_games))
        feats.append(qb_epa_ratings(g, team_games))
    feats.append(situational(g))

    df = pd.concat(feats, axis=1)
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    df["mkt_prob"] = market_prob(df)
    df["mkt_spread"] = df["spread_line"]
    df["mkt_total"] = df["total_line"]
    df["home_win"] = np.where(df["result"] > 0, 1.0, np.where(df["result"] < 0, 0.0, 0.5))
    df.loc[~df["played"], "home_win"] = np.nan
    return df
