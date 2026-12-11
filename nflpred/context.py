"""Game context the team ratings don't see: injury reports, referee crews, opening lines.

injury_features   who is listed Out/Doubtful/Questionable that week, weighted by how much he
                  usually plays (snap share in his earlier games). QBs are left out: QB-Elo
                  already handles the starter. nflverse injuries 2009+, snap counts 2012+.
referee_features  the referee's earlier games: how far totals landed over/under the line.
                  nflverse officials 2015+.
load_openers      opening and closing spread/total/moneyline from aussportsbetting.com's free
                  nfl.xlsx (personal use), matched to nflverse games.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .data import _download
from .teams import franchise

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
INJ_URL = BASE + "/injuries/injuries_{season}.csv"
SNAPS_URL = BASE + "/snap_counts/snap_counts_{season}.csv"
ROSTER_URL = BASE + "/rosters/roster_{season}.csv"
OFFICIALS_URL = BASE + "/officials/officials.csv"
PLAYERS_URL = BASE + "/players/players.csv"
OPENERS_URL = "https://www.aussportsbetting.com/historical_data/nfl.xlsx"


def _get(url: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        _download(url, path)
    return pd.read_csv(path, low_memory=False)


# --------------------------------------------------------------------------- injuries

def load_injury_inputs(seasons) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inj, snaps, rost = [], [], []
    for s in seasons:
        for url, name, bucket in ((INJ_URL, f"injuries_{s}.csv", inj), (SNAPS_URL, f"snap_counts_{s}.csv", snaps),
                                  (ROSTER_URL, f"roster_{s}.csv", rost)):
            try:
                bucket.append(_get(url.format(season=s), config.DATA_DIR / name))
            except Exception as e:  # pragma: no cover - network / season not published
                print(f"  ({name} unavailable: {e})")
    cat = lambda f: pd.concat(f, ignore_index=True) if f else pd.DataFrame()  # noqa: E731
    rost = cat(rost)
    try:   # nflverse master player list: gsis_id <-> pfr_id for every era (yearly rosters miss some)
        pl = _get(PLAYERS_URL, config.DATA_DIR / "players.csv")
        pfr = next((c for c in ("pfr_id", "pfr_player_id") if c in pl), None)
        if pfr and "gsis_id" in pl:
            rost = pd.concat([pl[["gsis_id", pfr]].rename(columns={pfr: "pfr_id"}),
                              rost[["gsis_id", "pfr_id"]] if {"gsis_id", "pfr_id"} <= set(rost) else None],
                             ignore_index=True)
    except Exception as e:  # pragma: no cover - network
        print(f"  (players.csv unavailable, using yearly rosters for player ids: {e})")
    return cat(inj), cat(snaps), rost


def _week_key(d: pd.DataFrame) -> pd.DataFrame:
    """Numeric season/week (some nflverse files store them as text) + sortable key season*100+week."""
    d = d.copy()
    for c in ("season", "week"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["season", "week"])
    d["season"] = d["season"].astype("int64")
    d["week"] = d["week"].astype("int64")
    d["key"] = d["season"] * 100 + d["week"]
    return d.sort_values("key").reset_index(drop=True)


def _span(x: pd.Series) -> str:
    u = sorted(set(int(v) for v in x.dropna()))
    if not u:
        return "none"
    missing = [y for y in range(u[0], u[-1] + 1) if y not in u]
    return f"{u[0]}-{u[-1]}" + (f" (missing {missing})" if missing else "")


def injury_features(games: pd.DataFrame, inj: pd.DataFrame, snaps: pd.DataFrame, rost: pd.DataFrame,
                    half_life: float = 3.0) -> pd.DataFrame:
    """Per game: home-minus-away snap-weighted players out (offense, defense) and questionable."""
    out = pd.DataFrame(index=games.index, columns=["inj_off_diff", "inj_def_diff", "inj_q_diff"], dtype=float)
    if inj.empty or snaps.empty or rost.empty:
        return out
    idmap = rost.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]].astype(str)
    s = snaps.dropna(subset=["pfr_player_id"]).astype({"pfr_player_id": str})
    s = s.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    s = _week_key(s)
    for c in ("offense_pct", "defense_pct"):
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0.0)
    g = s.groupby("gsis_id")
    for c in ("offense_pct", "defense_pct"):
        s[f"{c}_avg"] = g[c].transform(lambda x: x.ewm(halflife=half_life).mean())
    hist = s[["key", "gsis_id", "offense_pct_avg", "defense_pct_avg"]].sort_values("key")

    i = inj.copy()
    i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
    pos = i.get("position", pd.Series("", index=i.index)).astype(str)
    i = i[i["status"].isin(["out", "doubtful", "questionable"]) & (pos != "QB") & i["gsis_id"].notna() & i["team"].notna()]
    i = _week_key(i.astype({"gsis_id": str}))
    i = i.drop_duplicates(["season", "week", "team", "gsis_id"])
    i = pd.merge_asof(i, hist, on="key", by="gsis_id", allow_exact_matches=False)
    i[["offense_pct_avg", "defense_pct_avg"]] = i[["offense_pct_avg", "defense_pct_avg"]].fillna(0.0)
    i["team_fr"] = i["team"].map(franchise)
    i["is_out"] = i["status"].isin(["out", "doubtful"]).astype(float)
    i["is_q"] = (i["status"] == "questionable").astype(float)
    i["out_off"] = i["offense_pct_avg"] * i["is_out"]
    i["out_def"] = i["defense_pct_avg"] * i["is_out"]
    i["q_all"] = (i["offense_pct_avg"] + i["defense_pct_avg"]) * i["is_q"]
    t = i.groupby(["season", "week", "team_fr"])[["out_off", "out_def", "q_all"]].sum().reset_index()

    gg = games[["season", "week", "home_fr", "away_fr"]].copy()
    h = gg.merge(t, left_on=["season", "week", "home_fr"], right_on=["season", "week", "team_fr"], how="left")
    a = gg.merge(t, left_on=["season", "week", "away_fr"], right_on=["season", "week", "team_fr"], how="left")
    covered_seasons = set(i["season"]) & set(s["season"])
    print(f"  injury-report seasons: {_span(i['season'])}; snap-share seasons: {_span(s['season'])}; "
          f"used: {_span(pd.Series(sorted(covered_seasons)))}")
    covered = games["season"].isin(covered_seasons).to_numpy()
    for col, src in (("inj_off_diff", "out_off"), ("inj_def_diff", "out_def"), ("inj_q_diff", "q_all")):
        v = h[src].fillna(0.0).to_numpy() - a[src].fillna(0.0).to_numpy()
        out[col] = np.where(covered, v, np.nan)
    return out


POS_GROUP = {"QB": "qb", "RB": "skill", "HB": "skill", "FB": "skill", "WR": "skill", "TE": "skill",
             "T": "ol", "OT": "ol", "LT": "ol", "RT": "ol", "G": "ol", "OG": "ol", "LG": "ol", "RG": "ol", "C": "ol",
             "OL": "ol", "DE": "dl", "DT": "dl", "NT": "dl", "DL": "dl", "EDGE": "dl", "LB": "lb", "ILB": "lb",
             "OLB": "lb", "MLB": "lb", "CB": "db", "S": "db", "FS": "db", "SS": "db", "DB": "db", "SAF": "db"}
GROUPS = ["qb", "skill", "ol", "dl", "lb", "db"]


def injury_groups(inj: pd.DataFrame, snaps: pd.DataFrame, rost: pd.DataFrame, half_life: float = 3.0,
                  starter: float = 0.6) -> pd.DataFrame:
    """Per (season, week, team_fr): players listed Out or Doubtful by position group, each weighted
    by his usual snap share before that week (out_qb, out_skill, out_ol, out_dl, out_lb, out_db),
    plus ol_starters_out = O-linemen out who usually play 60%+ of snaps."""
    cols = [f"out_{g}" for g in GROUPS] + ["ol_starters_out"]
    if inj.empty or snaps.empty or rost.empty:
        return pd.DataFrame(columns=["season", "week", "team_fr"] + cols)
    idmap = rost.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]].astype(str)
    s = snaps.dropna(subset=["pfr_player_id"]).astype({"pfr_player_id": str})
    s = _week_key(s.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="inner"))
    for c in ("offense_pct", "defense_pct"):
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0.0)
    s = s.sort_values(["gsis_id", "key"])
    g = s.groupby("gsis_id")
    s["snap_avg"] = g["offense_pct"].transform(lambda x: x.ewm(halflife=half_life).mean()) + \
        g["defense_pct"].transform(lambda x: x.ewm(halflife=half_life).mean())
    hist = s[["key", "gsis_id", "snap_avg"]].sort_values("key")
    i = inj.copy()
    i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
    i = i[i["status"].isin(["out", "doubtful"]) & i["gsis_id"].notna() & i["team"].notna()]
    i = _week_key(i.astype({"gsis_id": str})).drop_duplicates(["season", "week", "team", "gsis_id"])
    i = pd.merge_asof(i, hist, on="key", by="gsis_id", allow_exact_matches=False)
    i["snap_avg"] = i["snap_avg"].fillna(0.0).clip(0, 1)
    i["grp"] = i.get("position", pd.Series("", index=i.index)).astype(str).str.upper().map(POS_GROUP)
    for gname in GROUPS:
        i[f"out_{gname}"] = i["snap_avg"] * (i["grp"] == gname)
    i["ol_starters_out"] = ((i["grp"] == "ol") & (i["snap_avg"] >= starter)).astype(float)
    i["team_fr"] = i["team"].map(franchise)
    t = i.groupby(["season", "week", "team_fr"])[cols].sum().reset_index()
    t.attrs["seasons"] = sorted(set(i["season"]) & set(s["season"]))
    return t


def team_week_merge(games: pd.DataFrame, t: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(home rows, away rows) of t's cols aligned to games' index (missing team-weeks = 0)."""
    gg = games[["season", "week", "home_fr", "away_fr"]]
    h = gg.merge(t, left_on=["season", "week", "home_fr"], right_on=["season", "week", "team_fr"], how="left")
    a = gg.merge(t, left_on=["season", "week", "away_fr"], right_on=["season", "week", "team_fr"], how="left")
    h.index = a.index = games.index
    return h[cols].fillna(0.0), a[cols].fillna(0.0)


# --------------------------------------------------------------------------- referees

def referee_features(games: pd.DataFrame, half_life: float = 16.0) -> pd.DataFrame:
    """ref_over: the referee's average (total - closing total) in his EARLIER games."""
    out = pd.DataFrame(index=games.index, columns=["ref_over", "ref_games"], dtype=float)
    try:
        o = _get(OFFICIALS_URL, config.DATA_DIR / "officials.csv")
    except Exception as e:  # pragma: no cover - network
        print(f"  (officials unavailable: {e})")
        return out
    pos = o["position"].astype(str).str.strip()
    o = o[pos.str.lower().isin(["referee", "r"])]
    ref = o.drop_duplicates("game_id").set_index("game_id")["official_name"]
    g = games[["game_id", "kickoff", "total_line", "home_score", "away_score"]].copy()
    g["ref"] = g["game_id"].map(ref)
    g["over_by"] = g["home_score"] + g["away_score"] - g["total_line"]
    g = g.sort_values("kickoff")
    has = g["ref"].notna()
    grp = g[has].groupby("ref")["over_by"]
    g.loc[has, "ref_over"] = grp.transform(lambda x: x.shift(1).ewm(halflife=half_life).mean())
    g.loc[has, "ref_games"] = g[has].groupby("ref").cumcount()
    g = g.reindex(games.index)
    out["ref_over"] = g["ref_over"].astype(float)
    out["ref_games"] = g["ref_games"].astype(float)
    return out


# --------------------------------------------------------------------------- opening lines

NICK = {"cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR", "bears": "CHI",
        "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB",
        "texans": "HOU", "colts": "IND", "jaguars": "JAX", "chiefs": "KC", "rams": "LA", "chargers": "LAC",
        "raiders": "LV", "dolphins": "MIA", "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG",
        "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "49ers": "SF", "seahawks": "SEA", "buccaneers": "TB",
        "titans": "TEN", "redskins": "WAS", "commanders": "WAS", "washington": "WAS"}


def team_code(name) -> str | None:
    words = re.findall(r"[a-z0-9]+", str(name).lower())
    for w in words:
        if w in NICK:
            return NICK[w]
    return None


def _norm(c) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def load_openers(path: str | Path | None = None) -> pd.DataFrame | None:
    """Rows: date, home_fr, away_fr, home_line_open/close, total_open/close, home/away decimal odds open/close."""
    path = Path(path) if path else config.DATA_DIR / "nfl.xlsx"
    if not path.exists():   # saved by the browser? (nfl.xlsx, nfl (1).xlsx, ...)
        found = sorted(Path.home().joinpath("Downloads").glob("nfl*.xlsx"), key=lambda f: f.stat().st_mtime)
        if found:
            import shutil
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(found[-1], path)
            print(f"  using {found[-1]} (copied to {path})")
    if not path.exists():
        try:
            _download(OPENERS_URL, path)
        except Exception as e:  # pragma: no cover - network
            print(f"  (opening lines: the site refused a scripted download - {e})\n"
                  "  Get it in your browser: open https://www.aussportsbetting.com/data/historical-nfl-results-and-odds-data/\n"
                  "  and click the NFL data download link (the file is nfl.xlsx). Leave it in your Downloads folder\n"
                  "  and run this script again - it finds the file there.")
            return None
    try:
        raw = pd.read_excel(path, header=None, nrows=10)
        hdr = next((i for i, row in raw.iterrows() if any(_norm(v) == "hometeam" for v in row.values)), 0)
        df = pd.read_excel(path, header=hdr)
    except Exception as e:
        print(f"  (could not read {path}: {e})\n  Download {OPENERS_URL} in your browser and save it as {path}")
        if path.stat().st_size < 200_000:   # an error page saved instead of the spreadsheet
            path.unlink()
        return None
    if "hometeam" not in {_norm(c) for c in df.columns}:
        print(f"  ({path} has no 'Home Team' column; opening-line test skipped)")
        return None
    cols = {_norm(c): c for c in df.columns}

    def col(*names):
        for n in names:
            if n in cols:
                return pd.to_numeric(df[cols[n]], errors="coerce") if n != "date" else df[cols[n]]
        return pd.Series(np.nan, index=df.index)
    out = pd.DataFrame({
        "date": pd.to_datetime(col("date"), errors="coerce"),
        "home_fr": df[cols["hometeam"]].map(team_code), "away_fr": df[cols["awayteam"]].map(team_code),
        "home_line_open": col("homelineopen"), "home_line_close": col("homelineclose", "homeline"),
        "total_open": col("totalscoreopen"), "total_close": col("totalscoreclose", "totalscore"),
        "home_odds_open": col("homeoddsopen"), "away_odds_open": col("awayoddsopen"),
        "home_odds_close": col("homeoddsclose", "homeodds"), "away_odds_close": col("awayoddsclose", "awayodds"),
    })
    return out.dropna(subset=["date", "home_fr", "away_fr"])


def merge_openers(games: pd.DataFrame, op: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Per game (games' index): spread_open, total_open, mkt_prob_open (nflverse sign: + = home favored)."""
    g = games[["game_id", "gameday", "home_fr", "away_fr", "spread_line"]].reset_index()
    flip = op.rename(columns={"home_fr": "away_fr", "away_fr": "home_fr", "home_odds_open": "away_odds_open",
                              "away_odds_open": "home_odds_open", "home_odds_close": "away_odds_close",
                              "away_odds_close": "home_odds_close"}).copy()
    flip[["home_line_open", "home_line_close"]] *= -1
    m = pd.concat([g.merge(op, on=["home_fr", "away_fr"]), g.merge(flip, on=["home_fr", "away_fr"])])
    m = m[(m["date"] - m["gameday"]).abs() <= pd.Timedelta(days=1)].drop_duplicates("index").set_index("index")
    # sign check against nflverse closing spreads (aussportsbetting home line is negative when home favored)
    ok = m["home_line_close"].notna() & m["spread_line"].notna()
    d_neg = (m.loc[ok, "spread_line"] + m.loc[ok, "home_line_close"]).abs().median()
    d_pos = (m.loc[ok, "spread_line"] - m.loc[ok, "home_line_close"]).abs().median()
    sign = -1.0 if d_neg <= d_pos else 1.0
    res = pd.DataFrame(index=games.index, columns=["spread_open", "total_open", "mkt_prob_open"], dtype=float)
    res.loc[m.index, "spread_open"] = sign * m["home_line_open"]
    res.loc[m.index, "total_open"] = m["total_open"]
    ph, pa = 1 / m["home_odds_open"], 1 / m["away_odds_open"]
    p = (ph / (ph + pa)).where(ph.notna() & pa.notna())
    from_spread = pd.Series(norm.cdf(res.loc[m.index, "spread_open"].astype(float) / config.MARGIN_SD), index=m.index)
    res.loc[m.index, "mkt_prob_open"] = p.fillna(from_spread)
    if verbose:
        n_open = int(res["spread_open"].notna().sum())
        agree = (sign * m.loc[ok, "home_line_close"] - m.loc[ok, "spread_line"]).abs()
        print(f"  opening lines matched to {len(m):,} games ({n_open:,} with an opening spread); "
              f"closing spreads agree with nflverse within 1 pt on {100 * (agree <= 1).mean():.0f}% of games")
    return res
