"""Anytime-touchdown model from free nflverse play-by-play.

    expected team TDs (rush + receiving) = r * implied team points        (from spread & total)
    player share     = recency-weighted share of the team's expected TDs, from opportunities
                       (carries and targets by field position, valued by league TD rates:
                       a carry at the 1 is worth far more than a target at midfield)
    lambda_player    = share * expected team TDs
    P(anytime TD)    = 1 - exp(-lambda)                                   (Poisson)

Only rushing/receiving TDs are modeled (return and defensive TDs are rare and not
predictable). Shares are shrunk toward a small prior so a player with two games of history
isn't treated as a goal-line back.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import _download
from .teams import franchise

PBP_TD_COLS = ["game_id", "season", "week", "season_type", "posteam", "yardline_100",
               "rusher_player_id", "receiver_player_id", "td_player_id", "td_team", "touchdown",
               "two_point_attempt"]
BUCKETS = [0, 1, 2, 3, 5, 10, 20, 40, 100]
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{season}.csv"


# --------------------------------------------------------------------------- data

def opportunities_from_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to (game, team, player, kind, yard bucket): opportunities and TDs."""
    p = pbp[pbp["posteam"].notna() & pbp["yardline_100"].notna()]
    if "two_point_attempt" in p:
        p = p[p["two_point_attempt"].fillna(0) == 0]
    td = (p["touchdown"].fillna(0) == 1) & (p["td_team"] == p["posteam"])
    frames = []
    for kind, col in (("rush", "rusher_player_id"), ("target", "receiver_player_id")):
        x = p[p[col].notna()]
        frames.append(pd.DataFrame({
            "game_id": x["game_id"], "season": x["season"], "week": x["week"], "team": x["posteam"],
            "player_id": x[col], "kind": kind,
            "bucket": pd.cut(x["yardline_100"], BUCKETS, labels=False, include_lowest=True),
            "td": (td[x.index] & (p.loc[x.index, "td_player_id"] == x[col])).astype(int)}))
    o = pd.concat(frames, ignore_index=True)
    return (o.groupby(["game_id", "season", "week", "team", "player_id", "kind", "bucket"])
             .agg(n=("td", "size"), tds=("td", "sum")).reset_index())


def load_opportunities(seasons, refresh: bool = False) -> pd.DataFrame:
    frames = []
    for s in seasons:
        cache = config.DATA_DIR / f"td_opps_{s}.csv"
        if cache.exists() and not refresh:
            frames.append(pd.read_csv(cache))
            continue
        raw = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        if refresh or not raw.exists():
            _download(config.PBP_URL.format(season=s), raw)
        pbp = pd.read_csv(raw, usecols=lambda c: c in PBP_TD_COLS, low_memory=False)
        o = opportunities_from_pbp(pbp)
        o.to_csv(cache, index=False)
        frames.append(o)
    return pd.concat(frames, ignore_index=True)


def load_roster(season: int, refresh: bool = False, max_age_hours: float | None = None) -> pd.DataFrame:
    """Season roster (latest team and status for each player). max_age_hours: download again
    when the saved copy is older than that (rosters change through the season)."""
    import time
    path = config.DATA_DIR / f"roster_{season}.csv"
    stale = max_age_hours is not None and path.exists() and time.time() - path.stat().st_mtime > max_age_hours * 3600
    if refresh or stale or not path.exists():
        tmp = path.with_suffix(".csv.part")
        try:
            _download(ROSTER_URL.format(season=season), tmp)
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            if not path.exists():
                raise
    r = pd.read_csv(path, low_memory=False)
    name = r["full_name"] if "full_name" in r else r.get("player_name")
    out = pd.DataFrame({"player_id": r["gsis_id"], "full_name": name, "team": r["team"],
                        "position": r.get("position")})
    if "status" in r:
        out["status"] = r["status"]
    return out.dropna(subset=["player_id", "full_name"])


def norm_name(name: str) -> str:
    s = re.sub(r"[.'\-]", "", str(name).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- model

class TDModel:
    def __init__(self, half_life: float = 5.0, prior_share: float = 0.02, prior_games: float = 2.0):
        self.half_life, self.prior_share, self.prior_games = half_life, prior_share, prior_games
        self.c, self.gamma = 1.0, 1.0   # calibration: lambda' = c * lambda ** gamma, fit on earlier seasons

    def fit(self, opps: pd.DataFrame, games: pd.DataFrame):
        """League TD rate per (kind, bucket) and TDs-per-point ratio, from the given history."""
        rates = opps.groupby(["kind", "bucket"]).agg(n=("n", "sum"), tds=("tds", "sum"))
        self.rates = (rates["tds"] / rates["n"]).rename("rate")
        team_td = opps.groupby(["game_id", "team"])["tds"].sum().reset_index()
        pts = _team_points(games)
        m = team_td.merge(pts, on=["game_id", "team"])
        self.r = float(m["tds"].sum() / m["points"].sum())
        return self

    def player_games(self, opps: pd.DataFrame) -> pd.DataFrame:
        o = opps.join(self.rates, on=["kind", "bucket"])
        o["xtd"] = o["n"] * o["rate"].fillna(0)
        pg = o.groupby(["game_id", "season", "week", "team", "player_id"]).agg(
            xtd=("xtd", "sum"), tds=("tds", "sum"), opps=("n", "sum")).reset_index()
        pg["team_xtd"] = pg.groupby(["game_id", "team"])["xtd"].transform("sum")
        pg["share"] = pg["xtd"] / pg["team_xtd"].replace(0, np.nan)
        return pg

    def pregame_shares(self, pg: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
        """Share each player carried INTO each of his games (only earlier games used),
        plus his share after his latest game (for upcoming games)."""
        pg = pg.merge(order, on="game_id", how="left").sort_values(["player_id", "kickoff"])
        d = 0.5 ** (1 / self.half_life)
        k, p0 = self.prior_games, self.prior_share
        pre = np.empty(len(pg))
        state = {}          # (player, team) -> (num, den): shares only count with the same team
        latest = {}
        for i, (pid, team, s) in enumerate(zip(pg["player_id"].to_numpy(), pg["team"].to_numpy(),
                                               pg["share"].fillna(0).to_numpy())):
            num, den = state.get((pid, team), (0.0, 0.0))
            pre[i] = (num + k * p0) / (den + k)
            num, den = d * num + s, d * den + 1
            state[(pid, team)] = (num, den)
            latest[(pid, team)] = (num + k * p0) / (den + k)
        pg["pre_share"] = pre
        self.latest_share = latest
        return pg

    def fit_calibration(self, share, team_points, scored):
        """lambda' = c * lambda ** gamma, fit by maximum likelihood on earlier seasons.
        gamma < 1 lifts small expected-TD values and trims large ones (the raw model was
        too low for part-time players and too high for featured ones)."""
        from scipy.optimize import minimize
        lam = np.clip(np.asarray(share, float) * self.r * np.asarray(team_points, float), 1e-6, None)
        y = np.asarray(scored, float)

        def nll(x):
            p = np.clip(1 - np.exp(-x[0] * lam ** x[1]), 1e-6, 1 - 1e-6)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        res = minimize(nll, x0=[1.0, 1.0], bounds=[(0.3, 3.0), (0.5, 1.5)], method="L-BFGS-B")
        self.c, self.gamma = float(res.x[0]), float(res.x[1])
        return self

    def prob(self, share, team_points):
        raw = np.clip(np.asarray(share, float) * self.r * np.asarray(team_points, float), 1e-6, None)
        lam = self.c * raw ** self.gamma
        return 1 - np.exp(-lam), lam


def _team_points(games: pd.DataFrame) -> pd.DataFrame:
    g = games[games["played"]]
    return pd.concat([
        pd.DataFrame({"game_id": g["game_id"], "team": g["home_team"], "points": g["home_score"]}),
        pd.DataFrame({"game_id": g["game_id"], "team": g["away_team"], "points": g["away_score"]})])


def implied_team_points(games: pd.DataFrame) -> pd.DataFrame:
    g = games[games["spread_line"].notna() & games["total_line"].notna()]
    h = (g["total_line"] + g["spread_line"]) / 2
    a = (g["total_line"] - g["spread_line"]) / 2
    return pd.concat([
        pd.DataFrame({"game_id": g["game_id"], "team": g["home_team"], "implied": h}),
        pd.DataFrame({"game_id": g["game_id"], "team": g["away_team"], "implied": a})])


def calibrate(games: pd.DataFrame, opps: pd.DataFrame, test_seasons, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward check: for each test season fit rates on earlier seasons, predict
    P(TD) for every player-game using pre-game shares and closing-line team totals."""
    order = games[["game_id", "kickoff"]]
    imp = implied_team_points(games)
    out = []
    for S in test_seasons:
        train = opps[opps["season"] < S]
        if train.empty:
            continue
        m = TDModel(**kw).fit(train, games[games["season"] < S])
        pg = m.player_games(opps[opps["season"] >= S - 3])
        pg = m.pregame_shares(pg, order).merge(imp, on=["game_id", "team"], how="inner")
        tr = pg[(pg["season"] < S) & (pg["season"] >= S - 2)]
        if len(tr):
            m.fit_calibration(tr["pre_share"], tr["implied"], tr["tds"] > 0)
        pg = pg[pg["season"] == S].copy()
        pg["c"], pg["gamma"] = m.c, m.gamma
        p, lam = m.prob(pg["pre_share"], pg["implied"])
        pg["p"] = p
        pg["scored"] = (pg["tds"] > 0).astype(int)
        out.append(pg)
    res = pd.concat(out, ignore_index=True)
    base = res["scored"].mean()
    y, p = res["scored"].to_numpy(), np.clip(res["p"].to_numpy(), 1e-6, 1 - 1e-6)
    summary = pd.DataFrame([{
        "player_games": len(res), "td_rate": base, "calibration_c": res["c"].mean(), "calibration_gamma": res["gamma"].mean(),
        "brier_model": np.mean((p - y) ** 2), "brier_baseline": np.mean((base - y) ** 2),
        "logloss_model": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
        "logloss_baseline": -np.mean(y * np.log(base) + (1 - y) * np.log(1 - base)),
    }])
    res["bin"] = pd.cut(res["p"], [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])
    calib = res.groupby("bin", observed=True).agg(n=("scored", "size"), predicted=("p", "mean"),
                                                  actual=("scored", "mean")).reset_index()
    return summary, calib


POS_GROUP = {"RB": "RB", "FB": "RB", "HB": "RB", "WR": "REC", "TE": "REC", "QB": "QB"}


def missed_games(pg: pd.DataFrame) -> dict:
    """(player, team) -> number of the team's games since the player's latest game for it."""
    pg = pg[pd.to_datetime(pg["kickoff"], errors="coerce").notna()]
    if pg.empty:
        return {}
    k = pd.to_datetime(pg["kickoff"]).astype("int64")
    pg = pg.assign(k=k.to_numpy())
    team_games = pg.drop_duplicates(["team", "game_id"])
    by_team = {t: np.sort(v.to_numpy()) for t, v in team_games.groupby("team")["k"]}
    last = pg.groupby(["player_id", "team"])["k"].max()
    return {(str(pid), t): int(len(by_team[t]) - np.searchsorted(by_team[t], v, side="right"))
            for (pid, t), v in last.items()}


def redistribute(r: pd.DataFrame, out_ids, missed: dict, half_life: float) -> pd.DataFrame:
    """Drop players who aren't playing and hand their share of the team's touchdown chances to
    healthy teammates at the same position (RB, WR/TE, QB; the whole team if none), in
    proportion to each teammate's own share.

    Teammates' shares are recency-weighted averages of games they played, so a player who has
    already missed games is partly accounted for: only the part of their share still in
    teammates' averages, 0.5 ** (missed games / half-life), is handed on. A player ruled out
    after playing last week passes on his whole share; one on injured reserve for two months
    passes on about a third."""
    out = r["player_id"].astype(str).isin({str(x) for x in out_ids})
    if not out.any():
        return r
    grp = r["position"].map(POS_GROUP).fillna("OTHER")
    fresh = np.array([0.5 ** (missed.get((str(p), t), 0) / half_life) for p, t in zip(r["player_id"], r["team"])])
    lost = (r["share"] * fresh)[out]
    keep = ~out
    add = pd.Series(0.0, index=r.index)
    for (team, g), v in lost.groupby([r.loc[out, "team"], grp[out]]).sum().items():
        mates = keep & (r["team"] == team) & (grp == g)
        if r.loc[mates, "share"].sum() <= 0:
            mates = keep & (r["team"] == team)
        tot = r.loc[mates, "share"].sum()
        if tot > 0:
            add[mates] += v * r.loc[mates, "share"] / tot
    res = r[keep].copy()
    res["share"] = res["share"] + add[keep]
    return res


def upcoming_probs(games: pd.DataFrame, opps: pd.DataFrame, roster: pd.DataFrame, out_ids=None,
                   **kw) -> pd.DataFrame:
    """Model P(anytime TD) for every rostered player in the next unplayed games.
    out_ids: players not playing this week (ruled Out/Doubtful, injured reserve, off the active
    roster). They are dropped and their share goes to teammates (see redistribute)."""
    m = TDModel(**kw).fit(opps, games)
    pg = m.player_games(opps)
    pg = m.pregame_shares(pg, games[["game_id", "kickoff"]])
    missed = missed_games(pg)
    pg = pg.merge(implied_team_points(games), on=["game_id", "team"], how="inner")
    recent = pg[pg["season"] >= pg["season"].max() - 2]
    if len(recent) > 500:
        m.fit_calibration(recent["pre_share"], recent["implied"], recent["tds"] > 0)
    up = games[~games["played"] & games["spread_line"].notna() & games["total_line"].notna()]
    last_played = games.loc[games["played"], "kickoff"].max()
    up = up[up["kickoff"] > last_played - pd.Timedelta(days=4)]
    nxt = up.sort_values("kickoff").drop_duplicates("home_team").drop_duplicates("away_team")
    imp = implied_team_points(nxt)
    r = roster.copy()
    r["team_fr"] = r["team"].map(franchise)
    imp["team_fr"] = imp["team"].map(franchise)
    r = r.merge(imp[["team_fr", "implied", "game_id"]], on="team_fr", how="inner")
    # only usage with his current team counts (a traded RB1 isn't his new team's RB1)
    r["share"] = [m.latest_share.get((pid, t)) for pid, t in zip(r["player_id"], r["team"])]
    r = r[r["share"].notna()]
    r["share_before_injuries"] = r["share"]
    if out_ids:
        r = redistribute(r, out_ids, missed, m.half_life)
    p, lam = m.prob(r["share"], r["implied"])
    return pd.DataFrame({"player": r["full_name"], "player_id": r["player_id"], "model_team": r["team"],
                         "game_id": r["game_id"],
                         "position": r["position"], "implied_team_pts": r["implied"], "share": r["share"],
                         "share_before_injuries": r["share_before_injuries"],
                         "lambda": lam, "p_model": p, "calibration_c": m.c, "calibration_gamma": m.gamma}).sort_values("p_model", ascending=False)
