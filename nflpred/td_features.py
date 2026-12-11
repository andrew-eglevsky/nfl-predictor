"""Usage-based features for an anytime-touchdown model, all strictly pre-game.

Per player-game (from play-by-play opportunity counts):
    rush_share      share of team carries
    rz_rush_share   share of team carries inside the 20
    gl_rush_share   share of team carries inside the 5 (goal line)
    tgt_share       share of team targets
    rz_tgt_share    share of team targets inside the 20
    ez_tgt_share    share of team targets inside the 10
    xtd_share       share of the team's expected TDs (carries/targets valued by field position)
    td_pg           touchdowns scored
    snap_pct        share of offensive snaps (optional, nflverse snap counts)
Each becomes a recency-weighted average over the player's EARLIER games with his current team
(pre_*), plus: team implied points (closing spread/total), opponent's TDs allowed (pre-game
average), games of history, and position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .td_model import implied_team_points

# bucket index from td_model.BUCKETS = [0,1,2,3,5,10,20,40,100]: <=3 -> inside 5, <=4 -> inside 10, <=5 -> inside 20
I5, I10, I20 = 3, 4, 5
COUNT_COLS = ["rush", "rush_rz", "rush_gl", "tgt", "tgt_rz", "tgt_ez", "xtd"]
SHARES = ["rush_share", "rz_rush_share", "gl_rush_share", "tgt_share", "rz_tgt_share", "ez_tgt_share", "xtd_share"]


def player_games(opps: pd.DataFrame, rates: pd.Series | None = None) -> pd.DataFrame:
    o = opps.copy()
    rush, tgt = o["kind"] == "rush", o["kind"] == "target"
    o["rush"] = np.where(rush, o["n"], 0)
    o["rush_rz"] = np.where(rush & (o["bucket"] <= I20), o["n"], 0)
    o["rush_gl"] = np.where(rush & (o["bucket"] <= I5), o["n"], 0)
    o["tgt"] = np.where(tgt, o["n"], 0)
    o["tgt_rz"] = np.where(tgt & (o["bucket"] <= I20), o["n"], 0)
    o["tgt_ez"] = np.where(tgt & (o["bucket"] <= I10), o["n"], 0)
    if rates is not None:
        o = o.join(rates.rename("rate"), on=["kind", "bucket"])
        o["xtd"] = o["n"] * o["rate"].fillna(0)
    else:
        o["xtd"] = 0.0
    keys = ["game_id", "season", "week", "team", "player_id"]
    pg = o.groupby(keys)[COUNT_COLS + ["tds"]].sum().reset_index()
    team = pg.groupby(["game_id", "team"])[COUNT_COLS].transform("sum")
    for c, s in zip(COUNT_COLS, SHARES):
        pg[s] = (pg[c] / team[c].replace(0, np.nan)).fillna(0.0)
    pg["td_pg"] = pg["tds"].astype(float)
    pg["scored"] = (pg["tds"] > 0).astype(int)
    return pg


def add_snaps(pg: pd.DataFrame, snaps: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """snaps: nflverse snap_counts (pfr_player_id, game_id, offense_pct); rosters: gsis_id/pfr_id map."""
    m = rosters.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]]
    s = snaps.merge(m, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    s = s.rename(columns={"gsis_id": "player_id"})[["game_id", "player_id", "offense_pct"]]
    pg = pg.merge(s, on=["game_id", "player_id"], how="left")
    pg["snap_pct"] = pg["offense_pct"].fillna(0.0)
    return pg.drop(columns="offense_pct")


def _ewm_cols(df: pd.DataFrame, cols, half_life: float, shift: bool) -> pd.DataFrame:
    g = df.groupby(["player_id", "team"], sort=False)
    out = {}
    for c in cols:
        if shift:
            out[f"pre_{c}"] = g[c].transform(lambda s: s.shift(1).ewm(halflife=half_life, ignore_na=True).mean())
        else:
            out[f"post_{c}"] = g[c].transform(lambda s: s.ewm(halflife=half_life, ignore_na=True).mean())
    return pd.DataFrame(out, index=df.index)


def defense_allowed(opps: pd.DataFrame, games: pd.DataFrame, half_life: float = 6.0) -> pd.DataFrame:
    """Pre-game average of offensive rush+receiving TDs each defense allowed."""
    scored = opps.groupby(["game_id", "team"])["tds"].sum().reset_index()
    g = games[["game_id", "home_team", "away_team", "kickoff"]]
    scored = scored.merge(g, on="game_id")
    scored["defense"] = np.where(scored["team"] == scored["home_team"], scored["away_team"], scored["home_team"])
    d = scored.sort_values("kickoff")
    d["opp_td_allowed"] = d.groupby("defense")["tds"].transform(lambda s: s.shift(1).ewm(halflife=half_life).mean())
    return d[["game_id", "defense", "opp_td_allowed"]]


def build(opps: pd.DataFrame, games: pd.DataFrame, rates: pd.Series | None = None,
          positions: pd.DataFrame | None = None, snaps_rosters: tuple | None = None,
          half_life: float = 5.0) -> tuple[pd.DataFrame, list[str]]:
    """Player-game rows with pre-game features and the target `scored`. Returns (rows, feature names)."""
    pg = player_games(opps, rates)
    feats = SHARES + ["td_pg"]
    if snaps_rosters is not None:
        pg = add_snaps(pg, *snaps_rosters)
        feats = feats + ["snap_pct"]
    pg = pg.merge(games[["game_id", "kickoff", "home_team", "away_team"]], on="game_id", how="left")
    pg = pg.sort_values(["player_id", "kickoff"]).reset_index(drop=True)
    pre = _ewm_cols(pg, feats, half_life, shift=True)
    pg = pd.concat([pg, pre], axis=1)
    pg["pre_games"] = pg.groupby(["player_id", "team"]).cumcount().clip(upper=10)
    pg = pg.merge(implied_team_points(games), on=["game_id", "team"], how="left")
    pg["opponent"] = np.where(pg["team"] == pg["home_team"], pg["away_team"], pg["home_team"])
    pg = pg.merge(defense_allowed(opps, games), left_on=["game_id", "opponent"], right_on=["game_id", "defense"],
                  how="left").drop(columns="defense")
    pg["xtd_lambda"] = pg["pre_xtd_share"].fillna(0) * pg["implied"].fillna(22) / 7.0
    cols = [f"pre_{f}" for f in feats] + ["pre_games", "implied", "opp_td_allowed", "xtd_lambda"]
    if positions is not None and len(positions):
        pos = positions.drop_duplicates("player_id").set_index("player_id")["position"]
        p = pg["player_id"].map(pos).fillna("OTHER")
        for k in ("RB", "WR", "TE", "QB"):
            pg[f"pos_{k}"] = (p == k).astype(int)
            cols.append(f"pos_{k}")
    pg[cols] = pg[cols].astype(float)
    return pg, cols


def latest_state(pg: pd.DataFrame, feats: list[str], half_life: float = 5.0) -> pd.DataFrame:
    """Each player's averages AFTER each game (used to price a later game he may not have
    touched the ball in, e.g. when scoring sportsbook prices)."""
    post = _ewm_cols(pg, feats, half_life, shift=False)
    st = pd.concat([pg[["player_id", "team", "kickoff"]], post], axis=1)
    st["post_games"] = pg.groupby(["player_id", "team"]).cumcount() + 1
    return st.sort_values("kickoff")
