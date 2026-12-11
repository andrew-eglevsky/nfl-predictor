"""Data loading from nflverse (with local caching) and cleaning.

Sources
-------
* games.csv (nflverse/nfldata): every game since 1999 with final score, closing spread,
  total and moneylines, rest days, roof/surface/temp/wind, starting QBs.
* play-by-play (nflverse-data releases): used only to build per-team-game EPA stats.
  Optional: the pipeline works without it.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .teams import franchise


# --------------------------------------------------------------------------- download

def _download(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nflpred/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            return dest
        except Exception as e:  # pragma: no cover - network
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last}")


# --------------------------------------------------------------------------- games

GAME_COLS = [
    "game_id", "season", "game_type", "week", "gameday", "weekday", "gametime",
    "away_team", "away_score", "home_team", "home_score", "location", "result", "total",
    "overtime", "away_rest", "home_rest", "away_moneyline", "home_moneyline", "spread_line",
    "away_spread_odds", "home_spread_odds", "total_line", "under_odds", "over_odds", "div_game", "roof", "surface", "temp", "wind", "away_qb_id", "home_qb_id",
    "away_qb_name", "home_qb_name", "stadium",
]


def load_games(path: str | Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Load and clean nflverse games. Downloads to data/games.csv if missing or refresh=True."""
    path = Path(path) if path else config.DATA_DIR / "games.csv"
    if refresh or not path.exists():
        _download(config.GAMES_URL, path)
    raw = pd.read_csv(path, low_memory=False)
    return clean_games(raw)


def clean_games(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[[c for c in GAME_COLS if c in raw.columns]].copy()
    df = df[df["season"] >= config.FIRST_SEASON].copy()

    gametime = df["gametime"].fillna("13:00") if "gametime" in df else "13:00"
    df["kickoff"] = pd.to_datetime(df["gameday"].astype(str) + " " + gametime.astype(str),
                                   errors="coerce")
    df["gameday"] = pd.to_datetime(df["gameday"], errors="coerce")
    df = df.sort_values(["kickoff", "game_id"]).reset_index(drop=True)

    for c in ["home_score", "away_score", "spread_line", "total_line", "home_moneyline",
              "away_moneyline", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds",
              "temp", "wind", "div_game", "overtime"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan

    df["home_fr"] = df["home_team"].map(franchise)
    df["away_fr"] = df["away_team"].map(franchise)
    df["neutral"] = (df.get("location", "Home") == "Neutral").astype(int)
    df["playoff"] = (df["game_type"] != "REG").astype(int)
    df["played"] = df["home_score"].notna() & df["away_score"].notna()
    df["result"] = df["home_score"] - df["away_score"]
    df["total"] = df["home_score"] + df["away_score"]
    df["div_game"] = df["div_game"].fillna(0).astype(int)

    roof = df.get("roof", pd.Series("outdoors", index=df.index)).fillna("outdoors")
    df["indoors"] = roof.isin(["dome", "closed"]).astype(int)

    # QB identifiers: prefer GSIS id, fall back to name
    for side in ("home", "away"):
        idc, namec = f"{side}_qb_id", f"{side}_qb_name"
        ids = df[idc].astype("object") if idc in df else pd.Series(np.nan, index=df.index, dtype="object")
        names = df[namec].astype("object") if namec in df else pd.Series(np.nan, index=df.index, dtype="object")
        df[f"{side}_qb"] = ids.where(ids.notna(), names)

    df = _compute_rest(df)
    return df


def _compute_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Days since each team's previous game in the same season (7 for week 1)."""
    long = pd.concat([
        df[["game_id", "season", "kickoff", "home_fr"]].rename(columns={"home_fr": "team"}).assign(side="home"),
        df[["game_id", "season", "kickoff", "away_fr"]].rename(columns={"away_fr": "team"}).assign(side="away"),
    ]).sort_values(["team", "kickoff"])
    long["prev"] = long.groupby(["team", "season"])["kickoff"].shift(1)
    long["rest_calc"] = (long["kickoff"].dt.normalize() - long["prev"].dt.normalize()).dt.days
    long["rest_calc"] = long["rest_calc"].fillna(7).clip(upper=21)
    piv = long.pivot_table(index="game_id", columns="side", values="rest_calc", aggfunc="first")
    df = df.merge(piv.rename(columns={"home": "home_rest_calc", "away": "away_rest_calc"}),
                  left_on="game_id", right_index=True, how="left")
    for side in ("home", "away"):
        col = f"{side}_rest"
        given = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
        df[col] = pd.Series(given, index=df.index).fillna(df[f"{side}_rest_calc"]).clip(upper=21)
        df.loc[df["week"] == 1, col] = 7  # offseason rest is not a "bye"
    return df.drop(columns=["home_rest_calc", "away_rest_calc"])


# --------------------------------------------------------------------------- play-by-play

PBP_COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "epa", "success",
            "pass", "rush", "qb_dropback", "qb_epa", "id", "qb_kneel", "qb_spike",
            # advanced: early downs, explosives, turnovers, CPOE, pass rate over expected, drives
            "down", "yards_gained", "interception", "fumble_lost", "cpoe", "pass_oe",
            "fixed_drive", "fixed_drive_result", "wp", "half_seconds_remaining",
            # round 2: special teams, sacks, penalties, 4th-down decisions
            "play_type", "ydstogo", "sack", "penalty_team", "penalty_yards"]
DRIVE_POINTS = {"Touchdown": 7.0, "Field goal": 3.0}


def _extra_team_stats(pbp: pd.DataFrame) -> pd.DataFrame | None:
    """Per (game, team): net special-teams EPA, go-for-it rate on 4th-and-2-or-less,
    penalty yards against."""
    pb = pbp[pbp["posteam"].notna()]
    frames = []
    if {"play_type", "defteam"} <= set(pb.columns):
        st = pb[pb["play_type"].isin(["punt", "field_goal", "kickoff", "extra_point"]) & pb["epa"].notna()]
        a = st.groupby(["game_id", "posteam"])["epa"].sum().rename("f")
        b = st.groupby(["game_id", "defteam"])["epa"].sum().rename("a")
        a.index.names = b.index.names = ["game_id", "team"]
        s = pd.concat([a, b], axis=1).fillna(0.0)
        frames.append((s["f"] - s["a"]).rename("off_st_epa"))
    if {"down", "ydstogo", "play_type"} <= set(pb.columns):
        f = pb[(pb["down"] == 4) & (pb["ydstogo"] <= 2) & pb["play_type"].isin(["pass", "run", "punt", "field_goal"])]
        go = f["play_type"].isin(["pass", "run"]).astype(float)
        r = go.groupby([f["game_id"], f["posteam"]]).mean().rename("off_go_rate")
        r.index.names = ["game_id", "team"]
        frames.append(r)
    if {"penalty_team", "penalty_yards"} <= set(pbp.columns):
        q = pbp[pbp["penalty_team"].notna()]
        r = q.groupby(["game_id", "penalty_team"])["penalty_yards"].sum().rename("off_penalty_yds")
        r.index.names = ["game_id", "team"]
        frames.append(r)
    if not frames:
        return None
    return pd.concat(frames, axis=1).reset_index()


def team_games_from_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate play-by-play into one row per (game, team) with offensive/defensive EPA
    and the game's primary QB (most dropbacks) with his EPA per dropback."""
    p = pbp[pbp["posteam"].notna() & pbp["epa"].notna()].copy()
    p = p[((p["pass"] == 1) | (p["rush"] == 1))]
    for c in ("qb_kneel", "qb_spike"):
        if c in p:
            p = p[p[c].fillna(0) == 0]
    p["pass_epa"] = p["epa"].where(p["pass"] == 1)
    p["rush_epa"] = p["epa"].where(p["rush"] == 1)

    agg = dict(plays=("epa", "size"), epa=("epa", "mean"), sr=("success", "mean"),
               pass_epa=("pass_epa", "mean"), rush_epa=("rush_epa", "mean"),
               pass_rate=("pass", "mean"))
    # advanced stats, when the play-by-play has the columns
    if "wp" in p and "half_seconds_remaining" in p:   # drop garbage time (game already decided)
        live = p["wp"].between(0.10, 0.90) & (p["half_seconds_remaining"] > 120)
        p["neutral_epa"] = p["epa"].where(live)
        agg["neutral_epa"] = ("neutral_epa", "mean")
    if "down" in p:
        p["early_epa"] = p["epa"].where(p["down"].isin([1, 2]))
        agg["early_epa"] = ("early_epa", "mean")
    if "yards_gained" in p:
        p["explosive"] = (((p["pass"] == 1) & (p["yards_gained"] >= 20)) |
                          ((p["rush"] == 1) & (p["yards_gained"] >= 10))).astype(float)
        agg["explosive"] = ("explosive", "mean")
    if "interception" in p and "fumble_lost" in p:
        p["turnover"] = (p["interception"].fillna(0) + p["fumble_lost"].fillna(0)).clip(upper=1)
        agg["turnover"] = ("turnover", "mean")
    if "cpoe" in p:
        agg["cpoe"] = ("cpoe", "mean")
    if "sack" in p and "qb_dropback" in p:
        p["sack_db"] = p["sack"].where(p["qb_dropback"] == 1)
        agg["sack_rate"] = ("sack_db", "mean")
    if "pass_oe" in p:
        agg["proe"] = ("pass_oe", "mean")
    off = p.groupby(["game_id", "posteam"]).agg(**agg).reset_index().rename(columns={"posteam": "team"})
    dfn = p.groupby(["game_id", "defteam"]).agg(**agg).reset_index().rename(columns={"defteam": "team"})
    off = off.rename(columns={c: f"off_{c}" for c in agg})
    dfn = dfn.rename(columns={c: f"def_{c}" for c in agg})
    tg = off.merge(dfn, on=["game_id", "team"], how="outer")

    if {"fixed_drive", "fixed_drive_result"} <= set(pbp.columns):   # points per drive
        d = (pbp[pbp["posteam"].notna() & pbp["fixed_drive"].notna()]
             .groupby(["game_id", "posteam", "fixed_drive"])["fixed_drive_result"].first().reset_index())
        d["pts"] = d["fixed_drive_result"].map(DRIVE_POINTS).fillna(0.0)
        ppd = d.groupby(["game_id", "posteam"]).agg(off_ppd=("pts", "mean"), off_drives=("pts", "size")).reset_index()
        tg = tg.merge(ppd.rename(columns={"posteam": "team"}), on=["game_id", "team"], how="left")
        o = tg[["game_id", "team", "off_ppd"]]
        m = o.merge(o, on="game_id", suffixes=("", "_o"))
        m = m.loc[m["team"] != m["team_o"], ["game_id", "team", "off_ppd_o"]].rename(columns={"off_ppd_o": "def_ppd"})
        tg = tg.merge(m, on=["game_id", "team"], how="left")

    extra = _extra_team_stats(pbp)
    if extra is not None:
        tg = tg.merge(extra, on=["game_id", "team"], how="left")
        if "off_penalty_yds" in tg:
            tg["off_penalty_yds"] = tg["off_penalty_yds"].fillna(0.0)

    db = p[p["qb_dropback"] == 1]
    qb = (db.groupby(["game_id", "posteam", "id"])
            .agg(qb_dropbacks=("qb_epa", "size"), qb_epa_sum=("qb_epa", "sum"))
            .reset_index().sort_values("qb_dropbacks", ascending=False)
            .drop_duplicates(["game_id", "posteam"]))
    qb["qb_epa_db"] = qb["qb_epa_sum"] / qb["qb_dropbacks"]
    qb = qb.rename(columns={"posteam": "team", "id": "pbp_qb_id"}).drop(columns="qb_epa_sum")
    tg = tg.merge(qb, on=["game_id", "team"], how="left")
    tg["team_fr"] = tg["team"].map(franchise)
    return tg


def load_team_games(seasons, refresh: bool = False) -> pd.DataFrame:
    """Per-team-game EPA and advanced stats for the given seasons, cached in
    data/team_games_v3_{season}.csv (play-by-play cached in data/pbp/)."""
    frames = []
    for s in seasons:
        cache = config.DATA_DIR / f"team_games_v3_{s}.csv"
        if cache.exists() and not refresh:
            frames.append(pd.read_csv(cache))
            continue
        raw_path = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        if refresh or not raw_path.exists():
            _download(config.PBP_URL.format(season=s), raw_path)
        pbp = pd.read_csv(raw_path, usecols=lambda c: c in PBP_COLS, low_memory=False)
        tg = team_games_from_pbp(pbp)
        tg["season"] = s
        tg.to_csv(cache, index=False)
        frames.append(tg)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
