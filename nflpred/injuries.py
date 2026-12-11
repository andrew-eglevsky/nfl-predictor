"""Who's playing this week: the official injury report, injured reserve and depth charts.

Sources
- Official NFL injury report (nflverse injuries_{season}.csv, refreshed through the week):
  game status (Out, Doubtful, Questionable) and practice participation for this week's games.
- Sleeper's public player list (api.sleeper.app, no key, refreshed twice a day): long-term
  absences (injured reserve, PUP, suspended) and depth charts, used to name the backup when a
  starting quarterback is ruled out.
- nflverse season roster status (RES = reserve lists such as injured reserve).

Players listed Out or Doubtful this week, or on a reserve list, are treated as not playing.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from . import config
from .context import INJ_URL
from .data import _download
from .teams import franchise

STATUSES = ["Out", "Doubtful", "Questionable", "Missed practice"]
GAME_STATUSES = ["Out", "Doubtful", "Questionable"]
COLS = ["season", "week", "team", "team_fr", "gsis_id", "full_name", "position", "status", "injury", "practice"]

SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
SLEEPER_TEAM = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
# Sleeper statuses that mean a player can't play for weeks. This week's Out/Doubtful come from the
# official report instead: Sleeper's can linger from last week's game until the new report.
LONG_TERM = {"IR", "PUP", "Sus", "NFI", "DNR"}
LONG_TERM_STATUS = {"Injured Reserve", "Physically Unable to Perform", "Non Football Injury", "Suspended"}
# nflverse roster status codes for players not on the active roster
ROSTER_INACTIVE = {"RES", "CUT", "RET", "UFA", "EXE", "SUS", "TRD", "TRC", "NWT", "RSN", "RSR", "PUP", "IR", "NFI"}


def _fresh(url: str, path: Path, max_age_hours: float) -> bool:
    """Download url to path when the saved copy is missing or older than max_age_hours.
    Writes to a temporary file first, so a failed download keeps the old copy."""
    if path.exists() and time.time() - path.stat().st_mtime <= max_age_hours * 3600:
        return True
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        _download(url, tmp)
        tmp.replace(path)
        return True
    except Exception as e:  # pragma: no cover - network
        print(f"(could not refresh {url}: {e})")
        tmp.unlink(missing_ok=True)
        return path.exists()


# --------------------------------------------------------------------------- official report

def injury_report(season: int, max_age_hours: float = 4.0) -> pd.DataFrame:
    """The season's injury file, downloaded again when the saved copy is older than max_age_hours
    (the report changes every day of game week). Falls back to the saved copy when offline."""
    path = config.DATA_DIR / f"injuries_{season}.csv"
    if not _fresh(INJ_URL.format(season=season), path, max_age_hours):
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(path, low_memory=False)


def week_status(season: int, week: int, report: pd.DataFrame | None = None) -> pd.DataFrame:
    """This week's report, latest entry per player: Out, Doubtful or Questionable once game
    statuses are out (usually Friday for Sunday games), else "Missed practice" for players who
    did not practice in their latest report."""
    r = injury_report(season) if report is None else report
    if r.empty or "report_status" not in r:
        return pd.DataFrame(columns=COLS)
    r = r[(pd.to_numeric(r["season"], errors="coerce") == season) & (pd.to_numeric(r["week"], errors="coerce") == week)]
    r = r[r["gsis_id"].notna()]
    if "date_modified" in r:
        r = r.sort_values("date_modified", kind="stable")
    r = r.drop_duplicates("gsis_id", keep="last")
    game = r["report_status"].fillna("").astype(str).str.strip().str.title()
    practice = r.get("practice_status", pd.Series("", index=r.index)).fillna("").astype(str)
    missed = pd.Series("", index=r.index).mask(practice.str.contains("Did Not", case=False), "Missed practice")
    r = r.assign(status=game.where(game.isin(GAME_STATUSES), missed))
    r = r[r["status"].isin(STATUSES)]
    out = pd.DataFrame({
        "season": season, "week": week, "team": r["team"], "team_fr": r["team"].map(franchise),
        "gsis_id": r["gsis_id"].astype(str), "full_name": r.get("full_name", r["gsis_id"]),
        "position": r.get("position", pd.Series("", index=r.index)).fillna(""), "status": r["status"],
        "injury": r.get("report_primary_injury", pd.Series("", index=r.index)).fillna(""),
        "practice": r.get("practice_status", pd.Series("", index=r.index)).fillna(""),
    })
    order = {s: i for i, s in enumerate(STATUSES)}
    return out.sort_values(["team_fr", "status"], key=lambda c: c.map(order) if c.name == "status" else c)


def refresh_now(season: int, min_age_minutes: float = 15.0) -> None:
    """Fetch the injury report again now (if the saved copy is older than min_age_minutes) and
    Sleeper's list if it is over an hour old, for checking right before kickoff."""
    _fresh(INJ_URL.format(season=season), config.DATA_DIR / f"injuries_{season}.csv", min_age_minutes / 60)
    _fresh(SLEEPER_URL, config.DATA_DIR / "sleeper_players.json", 1.0)


def out_ids(status: pd.DataFrame, include_doubtful: bool = True) -> set[str]:
    keep = ["Out", "Doubtful"] if include_doubtful else ["Out"]
    return set(status.loc[status["status"].isin(keep), "gsis_id"].astype(str))


# --------------------------------------------------------------------------- Sleeper

SLEEPER_COLS = ["gsis_id", "full_name", "team_fr", "position", "depth_chart_position", "depth_chart_order",
                "injury_status", "status"]


def sleeper_players(max_age_hours: float = 12.0, path: Path | None = None) -> pd.DataFrame:
    """Every NFL player on a team, with Sleeper's injury status and depth chart. Sleeper asks
    that this list be fetched at most about once a day, so it is saved and reused."""
    path = path or config.DATA_DIR / "sleeper_players.json"
    if not _fresh(SLEEPER_URL, path, max_age_hours):
        return pd.DataFrame(columns=SLEEPER_COLS)
    try:
        data = json.loads(path.read_text())
    except Exception:  # pragma: no cover - damaged download
        return pd.DataFrame(columns=SLEEPER_COLS)
    rows = []
    for p in data.values() if isinstance(data, dict) else []:
        team = p.get("team") if isinstance(p, dict) else None
        if not team:
            continue
        name = p.get("full_name") or " ".join(x for x in (p.get("first_name"), p.get("last_name")) if x)
        rows.append({"gsis_id": str(p.get("gsis_id") or "").strip(), "full_name": name,
                     "team_fr": franchise(SLEEPER_TEAM.get(team, team)), "position": p.get("position"),
                     "depth_chart_position": p.get("depth_chart_position"),
                     "depth_chart_order": p.get("depth_chart_order"),
                     "injury_status": p.get("injury_status"), "status": p.get("status")})
    df = pd.DataFrame(rows, columns=SLEEPER_COLS)
    df["depth_chart_order"] = pd.to_numeric(df["depth_chart_order"], errors="coerce")
    return df


def long_term_out(sleeper: pd.DataFrame | None, roster: pd.DataFrame | None = None,
                  roster_statuses: set[str] = ROSTER_INACTIVE) -> set[str]:
    """Players on injured reserve, PUP or suspended (Sleeper; matched by name and team when
    Sleeper has no NFL id for them), or off the active roster (nflverse roster status)."""
    from .td_model import norm_name
    ids: set[str] = set()
    if sleeper is not None and len(sleeper):
        s = sleeper[sleeper["injury_status"].isin(LONG_TERM) | sleeper["status"].isin(LONG_TERM_STATUS)]
        has = s["gsis_id"].astype(str).str.startswith("00-")
        ids |= set(s.loc[has, "gsis_id"].astype(str))
        if roster is not None and len(roster) and (~has).any():
            key = dict(zip(zip(roster["full_name"].map(norm_name), roster["team"].map(franchise)),
                           roster["player_id"].astype(str)))
            ids |= {key[k] for k in zip(s.loc[~has, "full_name"].map(norm_name), s.loc[~has, "team_fr"]) if k in key}
    if roster is not None and len(roster) and "status" in roster:
        st = roster["status"].astype(str).str.strip().str.upper()
        ids |= set(roster.loc[st.isin(roster_statuses), "player_id"].astype(str))
    return ids


# --------------------------------------------------------------------------- starting QBs

def listed_starters(games: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """The quarterback each team is expected to start this week: the listed starter, else the
    team's most recent starter (the same rule the game model uses)."""
    from .features import fill_starting_qbs
    g = fill_starting_qbs(games)
    g = g[(g["season"] == season) & (g["week"] == week) & ~g["played"]]
    rows = []
    for side in ("home", "away"):
        names = g[f"{side}_qb_name"] if f"{side}_qb_name" in g else pd.Series(None, index=g.index, dtype=object)
        for fr, qb, name in zip(g[f"{side}_fr"], g[f"{side}_qb"], names):
            rows.append({"team_fr": fr, "qb": None if pd.isna(qb) else str(qb),
                         "qb_name": name if isinstance(name, str) else None})
    return pd.DataFrame(rows, columns=["team_fr", "qb", "qb_name"])


def qb_changes(games: pd.DataFrame, season: int, week: int, out: set[str], report: pd.DataFrame | None = None,
               sleeper: pd.DataFrame | None = None, roster: pd.DataFrame | None = None) -> dict[str, dict]:
    """{team: {out_id, out_name, new_id, new_name, how}} for teams whose expected starting QB is
    ruled out. The replacement is the next healthy QB on Sleeper's depth chart; without that, the
    team's most recent other starter who is still on its active roster. Teams with no clear
    replacement are left out (the app warns instead)."""
    starters = listed_starters(games, season, week)
    report = report if report is not None and len(report) else pd.DataFrame(columns=COLS)
    out_names = {(r.team_fr, str(r.full_name).lower()) for r in report[report["status"].isin(["Out", "Doubtful"])].itertuples()}
    changes = {}
    for s in starters.itertuples():
        if s.qb is None:
            continue
        if not (s.qb in out or (s.qb_name and (s.team_fr, s.qb_name.lower()) in out_names)):
            continue
        new = _next_qb(games, s.team_fr, s.qb, out, sleeper, roster)
        if new and new["new_id"] != s.qb:
            changes[s.team_fr] = {"out_id": s.qb, "out_name": s.qb_name or _name(s.qb, sleeper, roster), **new}
    return changes


def _name(pid: str, sleeper, roster) -> str:
    for df, col in ((sleeper, "gsis_id"), (roster, "player_id")):
        if df is not None and len(df) and col in df:
            m = df.loc[df[col].astype(str) == str(pid), "full_name"]
            if len(m):
                return str(m.iloc[0])
    return str(pid)


def _next_qb(games, team, out_qb, out, sleeper, roster) -> dict | None:
    unavailable = {str(x) for x in out} | {str(out_qb)}
    if sleeper is not None and len(sleeper):
        s = sleeper
        q = s[(s["team_fr"] == team) & (s["depth_chart_position"] == "QB") & s["gsis_id"].astype(str).str.startswith("00-")
              & ~s["gsis_id"].astype(str).isin(unavailable) & ~s["injury_status"].isin(LONG_TERM | {"Out", "Doubtful"})
              & ~s["status"].isin(LONG_TERM_STATUS)]
        q = q.dropna(subset=["depth_chart_order"]).sort_values("depth_chart_order")
        if len(q):
            return {"new_id": str(q["gsis_id"].iloc[0]), "new_name": str(q["full_name"].iloc[0]), "how": "depth chart"}
    # fallback: the team's most recent other starter who is still on its active roster
    if roster is None or not len(roster):
        return None
    mine = roster[roster["team"].map(franchise) == team]
    if "status" in mine:
        mine = mine[~mine["status"].astype(str).str.strip().str.upper().isin(ROSTER_INACTIVE)]
    ok = set(mine.loc[mine["position"] == "QB", "player_id"].astype(str)) - unavailable
    played = games[games["played"]]
    starts = pd.concat([
        played.loc[played["home_fr"] == team, ["kickoff", "home_qb"]].rename(columns={"home_qb": "qb"}),
        played.loc[played["away_fr"] == team, ["kickoff", "away_qb"]].rename(columns={"away_qb": "qb"})])
    for qb in starts.sort_values("kickoff", ascending=False)["qb"].astype(str):
        if qb in ok:
            return {"new_id": qb, "new_name": _name(qb, sleeper, roster), "how": "most recent other starter"}
    return None
