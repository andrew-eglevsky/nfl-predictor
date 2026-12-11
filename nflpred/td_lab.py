"""Extra touchdown features to test on top of the usage model (scripts/td_research.py --lab).

Groups (every value is a pre-game, recency-weighted average of EARLIER games only):
    air       air-yards share, aDOT (average depth of target), WOPR (1.5*target share + 0.7*air share)
    luck      expected TDs per game and TDs over expected (do hot scorers cool off?)
    longrun   season-long usage (half-life 16 games) next to the recent usage (half-life 5)
    team      team pass rate over expected, red-zone pass rate, plays and red-zone plays per game
    opp_pos   opponent's TDs allowed to the player's position (RB / WR / TE)
    ngs_rec   Next Gen Stats receiving: separation, cushion, YAC over expected, share of intended air yards
    ngs_rush  Next Gen Stats rushing: rush yards over expected per carry, efficiency, 8+ man boxes
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import _download
from .td_features import SHARES, _ewm_cols

LAB_PBP_COLS = ["game_id", "season", "week", "posteam", "pass", "rush", "yardline_100", "air_yards",
                "receiver_player_id", "pass_oe", "qb_kneel", "qb_spike"]
NGS_URL = "https://github.com/nflverse/nflverse-data/releases/download/nextgen_stats/ngs_{kind}.csv.gz"
NGS_REC = ["avg_separation", "avg_cushion", "avg_yac_above_expectation", "percent_share_of_intended_air_yards"]
NGS_RUSH = ["rush_yards_over_expected_per_att", "efficiency", "percent_attempts_gte_eight_defenders"]


def pbp_extras(pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player air yards per game, team context per game) from raw play-by-play."""
    p = pbp[pbp["posteam"].notna() & ((pbp["pass"] == 1) | (pbp["rush"] == 1))].copy()
    for c in ("qb_kneel", "qb_spike"):
        if c in p:
            p = p[p[c].fillna(0) == 0]
    t = p[p["receiver_player_id"].notna()]
    air = (t.groupby(["game_id", "posteam", "receiver_player_id"])
           .agg(air_yards=("air_yards", lambda s: s.fillna(0).sum()), targets_pbp=("air_yards", "size"))
           .reset_index().rename(columns={"posteam": "team", "receiver_player_id": "player_id"}))
    tot = air.groupby(["game_id", "team"])["air_yards"].transform("sum")
    air["air_share"] = (air["air_yards"] / tot.where(tot > 0)).fillna(0.0).clip(-0.5, 1.5)
    air["adot"] = air["air_yards"] / air["targets_pbp"]
    rz = p["yardline_100"] <= 20
    p["rz_pass"] = np.where(rz, p["pass"], np.nan)
    p["rz_play"] = rz.astype(float)
    agg = dict(plays=("pass", "size"), rz_plays=("rz_play", "sum"), rz_pass_rate=("rz_pass", "mean"))
    if "pass_oe" in p:
        agg["proe"] = ("pass_oe", "mean")
    team = p.groupby(["game_id", "posteam"]).agg(**agg).reset_index().rename(columns={"posteam": "team"})
    return air[["game_id", "team", "player_id", "air_yards", "air_share", "adot"]], team


def load_pbp_extras(seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    airs, teams = [], []
    for s in seasons:
        ca, ct = config.DATA_DIR / f"td_air_{s}.csv", config.DATA_DIR / f"td_team_{s}.csv"
        if ca.exists() and ct.exists():
            airs.append(pd.read_csv(ca))
            teams.append(pd.read_csv(ct))
            continue
        raw = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        if not raw.exists():
            _download(config.PBP_URL.format(season=s), raw)
        pbp = pd.read_csv(raw, usecols=lambda c: c in LAB_PBP_COLS, low_memory=False)
        a, t = pbp_extras(pbp)
        a.to_csv(ca, index=False)
        t.to_csv(ct, index=False)
        airs.append(a)
        teams.append(t)
    return pd.concat(airs, ignore_index=True), pd.concat(teams, ignore_index=True)


def load_ngs(kind: str) -> pd.DataFrame | None:
    """Weekly Next Gen Stats ('receiving' or 'rushing'); None if it can't be downloaded."""
    path = config.DATA_DIR / f"ngs_{kind}.csv.gz"
    try:
        if not path.exists():
            _download(NGS_URL.format(kind=kind), path)
        d = pd.read_csv(path, low_memory=False)
    except Exception as e:  # pragma: no cover - network
        print(f"(Next Gen Stats {kind} unavailable: {e})")
        return None
    d = d[(d["week"] > 0)].rename(columns={"player_gsis_id": "player_id"})
    if "season_type" in d:
        d = d[d["season_type"] == "REG"]
    return d


def _team_pre(team: pd.DataFrame, games: pd.DataFrame, cols, half_life=6.0) -> pd.DataFrame:
    t = team.merge(games[["game_id", "kickoff"]], on="game_id").sort_values("kickoff")
    g = t.groupby("team")
    for c in cols:
        t[f"team_pre_{c}"] = g[c].transform(lambda s: s.shift(1).ewm(halflife=half_life, ignore_na=True).mean())
    return t[["game_id", "team"] + [f"team_pre_{c}" for c in cols]]


def _opp_pos(rows: pd.DataFrame, positions: pd.DataFrame, games: pd.DataFrame, half_life=6.0) -> pd.DataFrame:
    pos = positions.drop_duplicates("player_id").set_index("player_id")["position"]
    r = rows[["game_id", "team", "opponent", "player_id", "tds"]].copy()
    r["pos"] = r["player_id"].map(pos)
    r = r[r["pos"].isin(["RB", "WR", "TE"])]
    gt = rows[["game_id", "team", "opponent"]].drop_duplicates()
    grid = gt.assign(key=1).merge(pd.DataFrame({"pos": ["RB", "WR", "TE"], "key": 1}), on="key").drop(columns="key")
    s = r.groupby(["game_id", "team", "pos"])["tds"].sum().reset_index()
    grid = grid.merge(s, on=["game_id", "team", "pos"], how="left").fillna({"tds": 0.0})
    grid = grid.merge(games[["game_id", "kickoff"]], on="game_id").sort_values("kickoff")
    grid["opp_pos_td_allowed"] = grid.groupby(["opponent", "pos"])["tds"].transform(
        lambda x: x.shift(1).ewm(halflife=half_life).mean())
    return grid[["game_id", "opponent", "pos", "opp_pos_td_allowed"]]


def add_lab_features(rows: pd.DataFrame, games: pd.DataFrame, air: pd.DataFrame | None,
                     team: pd.DataFrame | None, positions: pd.DataFrame | None,
                     ngs_rec: pd.DataFrame | None, ngs_rush: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """Returns (rows with extra columns, {group label: [columns]})."""
    r = rows.sort_values(["player_id", "kickoff"]).reset_index(drop=True)
    groups = {}

    if air is not None and len(air):
        r = r.merge(air[["game_id", "team", "player_id", "air_share", "adot"]],
                    on=["game_id", "team", "player_id"], how="left")
        r["air_share"] = r["air_share"].fillna(0.0)
        r["wopr"] = 1.5 * r["tgt_share"] + 0.7 * r["air_share"]
        r = pd.concat([r, _ewm_cols(r, ["air_share", "adot", "wopr"], 5.0, shift=True)], axis=1)
        groups["Air-yards share, aDOT, WOPR"] = ["pre_air_share", "pre_adot", "pre_wopr"]

    r["tdoe"] = r["tds"] - r["xtd"]
    r = pd.concat([r, _ewm_cols(r, ["xtd", "tdoe"], 5.0, shift=True)], axis=1)
    groups["TD luck (TDs over expected)"] = ["pre_xtd", "pre_tdoe"]

    long_cols = ["rush_share", "tgt_share", "rz_rush_share", "rz_tgt_share", "xtd_share"]
    lr = _ewm_cols(r, long_cols, 16.0, shift=True)
    lr.columns = [c.replace("pre_", "long_") for c in lr.columns]
    r = pd.concat([r, lr], axis=1)
    groups["Season-long usage (vs recent)"] = list(lr.columns)

    if team is not None and len(team):
        tcols = [c for c in ["proe", "rz_pass_rate", "plays", "rz_plays"] if c in team]
        r = r.merge(_team_pre(team, games, tcols), on=["game_id", "team"], how="left")
        groups["Team pass tendency, pace, red-zone trips"] = [f"team_pre_{c}" for c in tcols]

    if positions is not None and len(positions):
        pos = positions.drop_duplicates("player_id").set_index("player_id")["position"]
        r["pos"] = r["player_id"].map(pos)
        r = r.merge(_opp_pos(r, positions, games), on=["game_id", "opponent", "pos"], how="left")
        groups["Opponent TDs allowed to position"] = ["opp_pos_td_allowed"]

    r = r.sort_values(["player_id", "kickoff"]).reset_index(drop=True)
    for d, cols, label in ((ngs_rec, NGS_REC, "Next Gen Stats receiving (separation, cushion, YAC+)"),
                           (ngs_rush, NGS_RUSH, "Next Gen Stats rushing (yards over expected, boxes)")):
        if d is None:
            continue
        cols = [c for c in cols if c in d]
        x = d.groupby(["season", "week", "player_id"])[cols].mean().reset_index()
        x = x.rename(columns={c: f"ngs_{c}" for c in cols})
        r = r.merge(x, on=["season", "week", "player_id"], how="left")
        r = pd.concat([r, _ewm_cols(r, [f"ngs_{c}" for c in cols], 5.0, shift=True)], axis=1)
        groups[label] = [f"pre_ngs_{c}" for c in cols]
    return r, groups


# --------------------------------------------------------------------------- injuries

VAC = ["xtd_share", "tgt_share", "rush_share", "rz_tgt_share", "rz_rush_share"]
INJ_TEAMMATES = "Injuries: teammates out (their touches go to others)"
INJ_LINES = "Injuries: own O-line, opponent's defense"


def _skill_pos(p: pd.Series) -> pd.Series:
    p = p.astype(str).str.upper()
    return p.where(p.isin(["RB", "WR", "TE", "QB"]), p.map({"FB": "RB", "HB": "RB"})).fillna("OTHER")


def td_injury_features(rows: pd.DataFrame, inj: pd.DataFrame | None, team_groups: pd.DataFrame | None = None,
                       positions: pd.DataFrame | None = None, history: pd.DataFrame | None = None,
                       half_life: float = 5.0) -> tuple[pd.DataFrame, dict]:
    """Adds injury features to player-game rows (needs season, week, team, opponent, kickoff,
    player_id, implied and the pre_* usage shares). Returns (rows, {group label: [columns]}).

    Teammates out: for every team-week, the usage shares (before that game) of teammates listed
    Out or Doubtful are added up (vac_*): that's the work that has to go to someone else. Each
    player's shares are then scaled up as if the freed-up work were spread in proportion
    (inj_adj_*), plus the freed-up share at his own position (vac_xtd_samepos).
    O-line / defense: the team's own O-line and the opponent's D-line, linebackers and
    secondary missing (snap-weighted), from context.injury_groups.
    history: rows to read the injured players' usage from (default: rows itself)."""
    from .context import _week_key
    from .td_features import latest_state
    from .teams import franchise

    r = rows.copy()
    r["team_fr"] = r["team"].map(franchise)
    r["opp_fr"] = r["opponent"].map(franchise)
    groups = {}
    if inj is not None and len(inj):
        h = (history if history is not None else r).sort_values(["player_id", "kickoff"]).reset_index(drop=True)
        st = latest_state(h, [c for c in VAC if c in h], half_life)
        st["st_team"] = st["team"].map(franchise)
        i = inj.copy()
        i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
        i = i[i["status"].isin(["out", "doubtful"]) & i["gsis_id"].notna() & i["team"].notna()]
        i = _week_key(i.astype({"gsis_id": str}))
        i["team_fr"] = i["team"].map(franchise)
        i = i.drop_duplicates(["season", "week", "team_fr", "gsis_id"])
        kick = r.groupby(["season", "week", "team_fr"], as_index=False)["kickoff"].min()
        i = i.merge(kick, on=["season", "week", "team_fr"], how="inner").rename(columns={"gsis_id": "player_id"})
        i["pos"] = _skill_pos(i.get("position", pd.Series("", index=i.index)))
        if len(i):
            i = pd.merge_asof(i.sort_values("kickoff"), st.drop(columns="team").astype({"player_id": str}).sort_values("kickoff"),
                              on="kickoff", by="player_id", allow_exact_matches=False, direction="backward")
            same = i["st_team"] == i["team_fr"]
            for c in VAC:
                i[f"vac_{c}"] = i[f"post_{c}"].where(same, 0.0).fillna(0.0) if f"post_{c}" in i else 0.0
            vcols = [f"vac_{c}" for c in VAC]
            tv = i.groupby(["season", "week", "team_fr"], as_index=False)[vcols].sum()
            tv[vcols] = tv[vcols].clip(upper=0.9)
            pv = (i.groupby(["season", "week", "team_fr", "pos"], as_index=False)["vac_xtd_share"].sum()
                   .rename(columns={"pos": "pos_key", "vac_xtd_share": "vac_xtd_samepos"}))
        else:
            vcols = [f"vac_{c}" for c in VAC]
            tv = pd.DataFrame(columns=["season", "week", "team_fr"] + vcols)
            pv = pd.DataFrame(columns=["season", "week", "team_fr", "pos_key", "vac_xtd_samepos"])
        if "position" in r:
            r["pos_key"] = _skill_pos(r["position"])
        elif positions is not None and len(positions):
            r["pos_key"] = _skill_pos(r["player_id"].map(positions.drop_duplicates("player_id").set_index("player_id")["position"]))
        else:
            r["pos_key"] = "OTHER"
        r = r.merge(tv, on=["season", "week", "team_fr"], how="left")
        r = r.merge(pv, on=["season", "week", "team_fr", "pos_key"], how="left")
        r[vcols + ["vac_xtd_samepos"]] = r[vcols + ["vac_xtd_samepos"]].astype(float).fillna(0.0)
        for c in ("xtd_share", "tgt_share", "rush_share"):
            r[f"inj_adj_{c}"] = r[f"pre_{c}"].fillna(0.0) / (1.0 - r[f"vac_{c}"])
        r["inj_adj_lambda"] = r["inj_adj_xtd_share"] * r["implied"].fillna(22) / 7.0
        groups[INJ_TEAMMATES] = ["vac_xtd_share", "vac_xtd_samepos", "inj_adj_xtd_share", "inj_adj_tgt_share",
                                 "inj_adj_rush_share", "inj_adj_lambda"]
    if team_groups is not None and len(team_groups):
        tg = team_groups
        own = tg[["season", "week", "team_fr", "out_ol", "out_skill"]].rename(
            columns={"out_ol": "inj_own_ol", "out_skill": "inj_own_skill"})
        opp = tg[["season", "week", "team_fr", "out_dl", "out_lb", "out_db"]].rename(
            columns={"team_fr": "opp_fr", "out_dl": "inj_opp_dl", "out_lb": "inj_opp_lb", "out_db": "inj_opp_db"})
        r = r.merge(own, on=["season", "week", "team_fr"], how="left").merge(opp, on=["season", "week", "opp_fr"], how="left")
        lc = ["inj_own_ol", "inj_own_skill", "inj_opp_dl", "inj_opp_lb", "inj_opp_db"]
        r[lc] = r[lc].astype(float).fillna(0.0)
        groups[INJ_LINES] = lc
    return r, groups
