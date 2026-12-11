#!/usr/bin/env python3
"""Edge lab, round 3: player value, weather, machine learning, upsets.

    python3 scripts/edge_lab.py

Rounds 1-2 tested team stats, injuries counted by snaps, referees and schedule spots. This round
tests what they didn't:

  A. Player value (WAR-style). Every passer, rusher and receiver gets expected points added ABOVE
     A REPLACEMENT-LEVEL PLAYER, per game, from play-by-play (only games before the one being
     predicted). Injury reports are then weighted by how good the missing players are, not just
     how much they play. Quarterbacks included.
  B. Weather for winners: wind and cold, wind against pass-heavy teams, dome and warm-weather
     teams playing in the cold.
  C. Machine learning: gradient-boosted trees on every stat at once (they find interactions a
     straight-line model misses), alone and on top of the closing line.
  D. Upsets (what Data by Faro sells): when our model likes the underdog, how often do they win,
     how often the market expected them to, and whether betting them at the real closing
     moneyline made money.
  E. The opening line, if data/nfl.xlsx is present (aussportsbetting.com; see feature_lab2.py):
     the same tests against the early-week number, which is softer than the close.
  F. Injuries by position group: O-line, D-line, linebackers, secondary, skill players (each
     weighted by the injured player's usual snap share); defenders also weighted by plays made
     (sacks, hits, interceptions, passes defensed, tackles for loss, forced fumbles); and a
     betting test against teams missing 2+ O-line starters.

Every test is walk-forward (trained only on earlier seasons) with 95% intervals clustered by week.
Outputs: output/edge_lab_*.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_lab import GROUPS, compare, logit, walk_forward_prob  # noqa: E402
from nflpred import config  # noqa: E402
from nflpred.backtest import tune_elo_params  # noqa: E402
from nflpred.context import (POS_GROUP, _week_key, injury_features, injury_groups,  # noqa: E402
                             load_injury_inputs, load_openers, merge_openers, team_week_merge)
from nflpred.data import _download, load_games, load_team_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.teams import franchise  # noqa: E402

warnings.filterwarnings("ignore")

REF_GROUPS = ["Elo", "QB-Elo (QB quality + QB changes)", "Points ratings", "Rest / travel / schedule",
              "EPA per play + success rate", "QB EPA per dropback"]
ADV_GROUPS = ["Early-down EPA", "Garbage-time-filtered EPA", "Explosive-play rate", "Turnover rate",
              "CPOE (QB accuracy)", "Pass rate over expected", "Points per drive"]
ROUND2 = ["st_epa_net_diff", "sack_rate_net_diff", "penalty_net_diff", "go_rate_net_diff", "drives_net_diff",
          "plays_net_diff", "inj_off_diff", "inj_def_diff", "inj_q_diff"]
PV = ["pv_out_qb_diff", "pv_out_skill_diff", "pv_q_diff"]
POSG = ["inj_ol_diff", "inj_dl_diff", "inj_lb_diff", "inj_db_diff", "inj_skill_diff", "ol_cluster_diff"]
DEF_W = {"sack_player_id": 1.0, "half_sack_1_player_id": 0.5, "half_sack_2_player_id": 0.5,
         "qb_hit_1_player_id": 0.3, "qb_hit_2_player_id": 0.3, "interception_player_id": 1.5,
         "pass_defense_1_player_id": 0.4, "pass_defense_2_player_id": 0.4, "tackle_for_loss_1_player_id": 0.5,
         "tackle_for_loss_2_player_id": 0.5, "forced_fumble_player_1_player_id": 1.0}
WEATHER = ["wind", "cold", "wind_x_pass", "dome_team_in_cold", "warm_team_in_cold"]
WARM_OUTDOOR = {"MIA", "TB", "JAX"}          # warm-weather teams with open-air stadiums
PV_COLS = {"game_id", "season", "week", "posteam", "epa", "qb_dropback", "rush", "pass", "qb_kneel", "qb_spike",
           "passer_player_id", "rusher_player_id", "receiver_player_id"}
TOP_N = {"pass": 32, "rush": 64, "target": 128}   # starters; everyone below is "replacement level"


def avail(df, cols):
    return [c for c in cols if c in df.columns and df[c].notna().mean() > 0.3]


# --------------------------------------------------------------------------- A. player value

def player_plays(seasons) -> pd.DataFrame:
    """Per player-game-role (pass/rush/target): plays and EPA, cached in data/pv_plays_{season}.csv."""
    frames = []
    for s in seasons:
        cache = config.DATA_DIR / f"pv_plays_{s}.csv"
        if cache.exists():
            frames.append(pd.read_csv(cache))
            continue
        raw = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        try:
            if not raw.exists():
                _download(config.PBP_URL.format(season=s), raw)
            p = pd.read_csv(raw, usecols=lambda c: c in PV_COLS, low_memory=False)
        except Exception as e:  # pragma: no cover - network
            print(f"  (play-by-play {s} unavailable: {e})")
            continue
        p = p[p["epa"].notna()].copy()
        for c in ("qb_dropback", "rush", "pass", "qb_kneel", "qb_spike"):
            p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else 0
        for c in ("passer_player_id", "rusher_player_id", "receiver_player_id"):
            if c not in p:
                p[c] = np.nan
        p = p[(p["qb_kneel"] == 0) & (p["qb_spike"] == 0)]
        db = p[p["qb_dropback"] == 1].assign(player=lambda x: x["passer_player_id"].fillna(x["rusher_player_id"]),
                                             role="pass")
        tg = p[(p["pass"] == 1) & p["receiver_player_id"].notna()].assign(player=lambda x: x["receiver_player_id"],
                                                                          role="target")
        ru = p[(p["rush"] == 1) & (p["qb_dropback"] == 0) & p["rusher_player_id"].notna()].assign(
            player=lambda x: x["rusher_player_id"], role="rush")
        pp = pd.concat([db, tg, ru]).dropna(subset=["player"])
        agg = (pp.groupby(["game_id", "season", "week", "posteam", "player", "role"])
                 .agg(n=("epa", "size"), epa=("epa", "sum")).reset_index())
        agg.to_csv(cache, index=False)
        frames.append(agg)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def player_value(plays: pd.DataFrame, half_life: float = 8.0, shrink: float = 4.0) -> pd.DataFrame:
    """Per player after each game: expected points added per game above replacement level
    (recent games weigh more; players with few games are pulled toward zero).
    Replacement level for each role = EPA per play of everyone outside the top-N by volume,
    taken from the PREVIOUS season so nothing is peeked at."""
    tot = plays.groupby(["season", "role", "player"]).agg(n=("n", "sum"), epa=("epa", "sum")).reset_index()
    rep = {}
    for (s, role), d in tot.groupby(["season", "role"]):
        bench = d.sort_values("n", ascending=False).iloc[TOP_N[role]:]
        if bench["n"].sum() > 50:
            rep[(int(s), role)] = bench["epa"].sum() / bench["n"].sum()
    pl = plays.copy()
    pl["repl"] = [rep.get((int(s) - 1, r), rep.get((int(s), r), 0.0)) for s, r in zip(pl["season"], pl["role"])]
    pl["par"] = pl["epa"] - pl["n"] * pl["repl"]
    pg = _week_key(pl.groupby(["game_id", "season", "week", "player"], as_index=False)["par"].sum())
    pg = pg.sort_values(["player", "key"])
    g = pg.groupby("player")["par"]
    pg["games"] = g.cumcount() + 1
    pg["value"] = g.transform(lambda x: x.ewm(halflife=half_life).mean()) * pg["games"] / (pg["games"] + shrink)
    return pg[["key", "player", "value", "games"]].sort_values("key").reset_index(drop=True)


def value_injury_features(games: pd.DataFrame, inj: pd.DataFrame, pv: pd.DataFrame) -> pd.DataFrame:
    """Per game, home minus away: value of QBs out, of other players out, of players questionable."""
    out = pd.DataFrame(index=games.index, columns=PV, dtype=float)
    if inj.empty or pv.empty:
        return out
    i = inj.copy()
    i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
    i = i[i["status"].isin(["out", "doubtful", "questionable"]) & i["gsis_id"].notna() & i["team"].notna()]
    i = _week_key(i.astype({"gsis_id": str})).drop_duplicates(["season", "week", "team", "gsis_id"])
    hist = pv.rename(columns={"player": "gsis_id"}).astype({"gsis_id": str})[["key", "gsis_id", "value"]]
    i = pd.merge_asof(i, hist.sort_values("key"), on="key", by="gsis_id", allow_exact_matches=False)
    i["value"] = i["value"].fillna(0.0).clip(lower=0.0)      # only players better than replacement count
    is_qb = i.get("position", pd.Series("", index=i.index)).astype(str).eq("QB")
    is_out = i["status"].isin(["out", "doubtful"])
    i["out_qb"] = i["value"] * (is_out & is_qb)
    i["out_skill"] = i["value"] * (is_out & ~is_qb)
    i["q_all"] = i["value"] * i["status"].eq("questionable")
    i["team_fr"] = i["team"].map(franchise)
    t = i.groupby(["season", "week", "team_fr"])[["out_qb", "out_skill", "q_all"]].sum().reset_index()
    gg = games[["season", "week", "home_fr", "away_fr"]]
    h = gg.merge(t, left_on=["season", "week", "home_fr"], right_on=["season", "week", "team_fr"], how="left")
    a = gg.merge(t, left_on=["season", "week", "away_fr"], right_on=["season", "week", "team_fr"], how="left")
    pv_seasons = set((pv["key"] // 100).astype(int))
    covered = games["season"].isin(set(i["season"]) & pv_seasons).to_numpy()
    for col, src in zip(PV, ("out_qb", "out_skill", "q_all")):
        out[col] = np.where(covered, h[src].fillna(0.0).to_numpy() - a[src].fillna(0.0).to_numpy(), np.nan)
    return out


# --------------------------------------------------------------------------- F. injuries by position

def position_features(games: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Home minus away: snap-weighted players out by position group; O-line clusters (2+ starters)."""
    out = pd.DataFrame(index=games.index, columns=POSG + ["ol_cluster_home", "ol_cluster_away"], dtype=float)
    if t.empty:
        return out
    cols = ["out_ol", "out_dl", "out_lb", "out_db", "out_skill", "ol_starters_out"]
    h, a = team_week_merge(games, t, cols)
    covered = games["season"].isin(t.attrs.get("seasons", sorted(t["season"].unique()))).to_numpy()
    for name, c in zip(POSG[:5], cols[:5]):
        out[name] = np.where(covered, h[c] - a[c], np.nan)
    ch, ca = (h["ol_starters_out"] >= 2).astype(float), (a["ol_starters_out"] >= 2).astype(float)
    out["ol_cluster_diff"] = np.where(covered, ch - ca, np.nan)
    out["ol_cluster_home"] = np.where(covered, ch, np.nan)
    out["ol_cluster_away"] = np.where(covered, ca, np.nan)
    return out


def defense_plays(seasons) -> pd.DataFrame:
    """Per defender-game: weighted plays made (cached in data/pv_def_{season}.csv)."""
    frames = []
    for s in seasons:
        cache = config.DATA_DIR / f"pv_def_{s}.csv"
        if cache.exists():
            frames.append(pd.read_csv(cache))
            continue
        raw = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        if not raw.exists():
            continue
        p = pd.read_csv(raw, usecols=lambda c: c in set(DEF_W) | {"game_id"}, low_memory=False)
        parts = [p[["game_id", c]].dropna().rename(columns={c: "player"}).assign(w=w) for c, w in DEF_W.items() if c in p]
        if not parts:
            continue
        d = pd.concat(parts).groupby(["game_id", "player"], as_index=False)["w"].sum().rename(columns={"w": "dplays"})
        d.to_csv(cache, index=False)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["game_id", "player", "dplays"])


def defense_value(dplays: pd.DataFrame, snaps: pd.DataFrame, rost: pd.DataFrame, half_life: float = 8.0,
                  shrink: float = 4.0) -> pd.DataFrame:
    """Per defender after each game he played (snap counts): plays made per game, recent games
    weighted more, few-game players pulled toward zero."""
    idmap = rost.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]].astype(str)
    s = snaps.dropna(subset=["pfr_player_id"]).astype({"pfr_player_id": str})
    s = s[pd.to_numeric(s["defense_pct"], errors="coerce").fillna(0) > 0]
    s = s.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    s = s[["game_id", "season", "week", "gsis_id"]].rename(columns={"gsis_id": "player"})   # snap files have a 'player' name column
    s = _week_key(s.drop_duplicates(["game_id", "player"]))
    s = s.merge(dplays.astype({"player": str}), on=["game_id", "player"], how="left").fillna({"dplays": 0.0})
    s = s.sort_values(["player", "key"])
    g = s.groupby("player")["dplays"]
    s["games"] = g.cumcount() + 1
    s["value"] = g.transform(lambda x: x.ewm(halflife=half_life).mean()) * s["games"] / (s["games"] + shrink)
    return s[["key", "player", "value"]].sort_values("key").reset_index(drop=True)


def defense_injury_feature(games: pd.DataFrame, inj: pd.DataFrame, dv: pd.DataFrame) -> pd.Series:
    """Home minus away: plays-made value of defenders listed Out or Doubtful."""
    out = pd.Series(np.nan, index=games.index, name="pv_out_def_diff")
    if inj.empty or dv.empty:
        return out
    i = inj.copy()
    i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
    grp = i.get("position", pd.Series("", index=i.index)).astype(str).str.upper().map(POS_GROUP)
    i = i[i["status"].isin(["out", "doubtful"]) & grp.isin(["dl", "lb", "db"]) & i["gsis_id"].notna() & i["team"].notna()]
    i = _week_key(i.astype({"gsis_id": str})).drop_duplicates(["season", "week", "team", "gsis_id"])
    i = pd.merge_asof(i, dv.rename(columns={"player": "gsis_id"}), on="key", by="gsis_id", allow_exact_matches=False)
    i["team_fr"] = i["team"].map(franchise)
    t = i.assign(v=i["value"].fillna(0.0)).groupby(["season", "week", "team_fr"], as_index=False)["v"].sum()
    h, a = team_week_merge(games, t, ["v"])
    covered = games["season"].isin(set(i["season"]) & set((dv["key"] // 100).astype(int))).to_numpy()
    out[:] = np.where(covered, h["v"] - a["v"], np.nan)
    return out


def wilson(w, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = w / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def ol_cluster_bets(t: pd.DataFrame) -> list[dict]:
    """Bet AGAINST a team missing 2+ O-line starters (opponent isn't), at the closing spread (-110)."""
    rows = []
    t = t.dropna(subset=["ol_cluster_home", "ol_cluster_away", "spread_line", "result"])
    for name, m, side in (("home team missing 2+ O-line starters: bet the away team", (t["ol_cluster_home"] == 1) & (t["ol_cluster_away"] == 0), -1),
                          ("away team missing 2+ O-line starters: bet the home team", (t["ol_cluster_away"] == 1) & (t["ol_cluster_home"] == 0), 1)):
        x = t[m]
        if len(x) < 20:
            continue
        cover = side * (x["result"] - x["spread_line"])
        w, l = int((cover > 0).sum()), int((cover < 0).sum())
        lo, hi = wilson(w, w + l)
        hurt_won = np.where(side == -1, x["home_win"] == 1, x["home_win"] == 0)
        hurt_mkt = np.where(side == -1, x["mkt_prob"], 1 - x["mkt_prob"])
        rows.append({"spot": name, "games": len(x), "record": f"{w}-{l}", "win_pct": round(100 * w / max(w + l, 1), 1),
                     "win_ci": f"{lo:.1f}-{hi:.1f}", "injured_team_won_pct": round(100 * hurt_won.mean(), 1),
                     "market_expected_pct": round(100 * hurt_mkt.mean(), 1)})
    return rows


# --------------------------------------------------------------------------- B. weather

def weather_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "proe_net_diff" in df:
        out["wind_x_pass"] = df["wind"] * df["proe_net_diff"].fillna(0.0)
    dome = df.groupby(["season", "home_fr"])["indoors"].mean()          # share of a team's home games under a roof
    away_dome = pd.Series([dome.get((s, t), 0.0) for s, t in zip(df["season"], df["away_fr"])], index=df.index)
    out["dome_team_in_cold"] = df["cold"] * (away_dome >= 0.5)
    out["warm_team_in_cold"] = df["cold"] * df["away_fr"].isin(WARM_OUTDOOR)
    return out


# --------------------------------------------------------------------------- C. machine learning

def walk_forward_gbm(df, cols, seasons, train_start) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for S in seasons:
        tr = df[(df["season"] >= train_start) & (df["season"] < S)]
        te = df[df["season"] == S]
        if te.empty or len(tr) < 500:
            continue
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=250, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[cols], tr["home_win"].astype(int))   # handles missing values itself
        out.loc[te.index] = m.predict_proba(te[cols])[:, 1]
    return out


# --------------------------------------------------------------------------- D. upsets

def american_to_decimal(ml):
    ml = pd.to_numeric(ml, errors="coerce")
    return np.where(ml > 0, 1 + ml / 100, 1 + 100 / ml.abs())


def roi_ci(profit, weeks, n=2000, seed=0):
    d = pd.DataFrame({"p": profit, "w": weeks}).groupby("w")["p"].agg(["sum", "count"])
    if len(d) < 5:
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    r = d["sum"].to_numpy()[idx].sum(1) / d["count"].to_numpy()[idx].sum(1)
    return tuple(np.percentile(r, [2.5, 97.5]))


def upset_table(t: pd.DataFrame, p_model: np.ndarray, model_name: str) -> list[dict]:
    t = t.assign(p_model=p_model)
    t = t[t["p_model"].notna() & t["home_moneyline"].notna() & t["away_moneyline"].notna()]
    home_dog = t["mkt_prob"] < 0.5
    dog_mkt = np.where(home_dog, t["mkt_prob"], 1 - t["mkt_prob"])
    dog_model = np.where(home_dog, t["p_model"], 1 - t["p_model"])
    dog_won = np.where(home_dog, t["home_win"] == 1, t["home_win"] == 0)
    dog_dec = np.where(home_dog, american_to_decimal(t["home_moneyline"]), american_to_decimal(t["away_moneyline"]))
    rows = []
    for name, m in [("Model picks the underdog to win (model over 50%)", dog_model > 0.5),
                    ("Model gives the underdog 5+ pts more than the market", dog_model - dog_mkt >= 0.05),
                    ("Model gives the underdog 10+ pts more than the market", dog_model - dog_mkt >= 0.10),
                    ("Every underdog (for comparison)", np.ones(len(t), bool))]:
        if m.sum() < 20:
            continue
        profit = np.where(dog_won[m], dog_dec[m] - 1, -1.0)
        lo, hi = roi_ci(profit, t["wk"].to_numpy()[m])
        w, n = int(dog_won[m].sum()), int(m.sum())
        rows.append({"model": model_name, "bet": name, "games": n, "underdog_won_pct": round(100 * w / n, 1),
                     "market_expected_pct": round(100 * dog_mkt[m].mean(), 1),
                     "model_expected_pct": round(100 * dog_model[m].mean(), 1),
                     "net_picks_vs_favorite": w - (n - w),
                     "roi_pct_at_closing_moneyline": round(100 * profit.mean(), 1),
                     "roi_ci": f"{100 * lo:+.1f} to {100 * hi:+.1f}",
                     "profit_per_10_dollar_bet": round(10 * profit.sum(), 0)})
    return rows


def market_calibration(t: pd.DataFrame) -> pd.DataFrame:
    dog = np.minimum(t["mkt_prob"], 1 - t["mkt_prob"])
    dog_won = np.where(t["mkt_prob"] < 0.5, t["home_win"] == 1, t["home_win"] == 0)
    b = pd.cut(dog, [0, .2, .3, .4, .5], labels=["under 20%", "20-30%", "30-40%", "40-50%"])
    return (pd.DataFrame({"market gave the underdog": b, "p": dog, "won": dog_won})
              .groupby("market gave the underdog", observed=True)
              .agg(games=("won", "size"), market_said=("p", "mean"), underdogs_won=("won", "mean"))
              .assign(market_said=lambda x: (100 * x["market_said"]).round(1),
                      underdogs_won=lambda x: (100 * x["underdogs_won"]).round(1)).reset_index())


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games")
    ap.add_argument("--team-games")
    ap.add_argument("--openers", help="aussportsbetting nfl.xlsx (default data/nfl.xlsx or ~/Downloads/nfl*.xlsx)")
    ap.add_argument("--no-context", action="store_true", help="skip injury/play-by-play downloads (testing)")
    ap.add_argument("--pbp-start", type=int, default=2006)
    ap.add_argument("--train-start", type=int, default=2010)
    ap.add_argument("--first-test", type=int, default=2013)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)

    games = load_games(args.games)
    last = int(games.loc[games["played"], "season"].max())
    played_seasons = [s for s in sorted(games.loc[games["played"], "season"].unique()) if s >= args.pbp_start]
    if args.team_games:
        tg = pd.read_csv(args.team_games)
    else:
        print(f"play-by-play {played_seasons[0]}-{played_seasons[-1]} (cached after the first run) ...")
        tg = load_team_games(played_seasons)
    pfile = out / "params.json"
    if pfile.exists():
        prm = json.loads(pfile.read_text())
        elo_p, qb_p = prm["elo"], prm["qbelo"]
    else:
        elo_p, qb_p = tune_elo_params(games, verbose=False)
    print("building features ...")
    df = build_features(games, tg, elo_params=elo_p, qbelo_params=qb_p)
    for c in ("home_fr", "away_fr", "home_moneyline", "away_moneyline", "indoors"):
        if c not in df and c in games:
            df[c] = games[c]

    if not args.no_context:
        print("player value from play-by-play (cached after the first run) ...")
        inj = snaps = rost = pd.DataFrame()
        try:
            pv = player_value(player_plays(played_seasons))
            print(f"  {pv['player'].nunique():,} players valued")
            inj, snaps, rost = load_injury_inputs(range(max(2009, args.train_start - 1), last + 1))
            df = df.join(value_injury_features(games, inj, pv))
            df = df.join(injury_features(games, inj, snaps, rost))
            print(f"  value-weighted injuries on {int(df['pv_out_skill_diff'].notna().sum()):,} games")
        except Exception as e:
            print(f"  (player value skipped: {type(e).__name__}: {e})")
        print("injuries by position group, defenders by plays made ...")
        try:
            df = df.join(position_features(games, injury_groups(inj, snaps, rost)))
            dv = defense_value(defense_plays(played_seasons), snaps, rost)
            df = df.join(defense_injury_feature(games, inj, dv))
            print(f"  position-group injuries on {int(df['inj_ol_diff'].notna().sum()):,} games; "
                  f"{dv['player'].nunique():,} defenders valued")
        except Exception as e:
            print(f"  (position-group injuries skipped: {type(e).__name__}: {e})")
    df = df.join(weather_features(df))
    has_open = False
    try:
        op = load_openers(args.openers)
        if op is not None:
            df = df.join(merge_openers(games, op))
            has_open = df["spread_open"].notna().sum() > 300
    except Exception as e:
        print(f"  (opening lines skipped: {type(e).__name__}: {e})")

    ref_cols = [c for g in REF_GROUPS for c in GROUPS[g]]
    adv_cols = [c for g in ADV_GROUPS for c in GROUPS[g]]
    base = df[df["played"] & (df["home_win"] != 0.5) & (df["season"] >= args.train_start)].copy()
    base["mkt_logit"] = logit(base["mkt_prob"])
    base["wk"] = base["season"].astype(str) + "-" + base["week"].astype(str)
    ref = avail(base, ref_cols)
    everything = avail(base, ref_cols + adv_cols + ROUND2 + PV + WEATHER + POSG + ["pv_out_def_diff"])
    pv_cols, wx_cols = avail(base, PV), avail(base, WEATHER)
    pos_cols, def_cols = avail(base, POSG), avail(base, ["pv_out_def_diff"])

    def wf(d, cols):
        return walk_forward_prob(d, cols, range(args.first_test - 2, last + 1), args.train_start)

    rows = []
    # ---- A. player value
    if pv_cols:
        d = base.dropna(subset=ref + pv_cols + ["mkt_logit"]).copy()
        hv = sorted(d["season"].unique())
        first = max(args.first_test, hv[min(2, len(hv) - 1)])
        test = d[d["season"] >= first]
        print(f"\nA. player value: {len(test):,} test games ({first}-{last})")
        ref_p, mkt_p = wf(d, ref).loc[test.index], wf(d, ["mkt_logit"]).loc[test.index]
        rows.append(compare(test, ref_p, wf(d, ref + pv_cols).loc[test.index], "+ injuries weighted by player value",
                            "best stats model", "A. player value (WAR-style)"))
        snap = avail(d, ["inj_off_diff", "inj_def_diff", "inj_q_diff"])
        if snap:
            rows.append(compare(test, ref_p, wf(d, ref + snap).loc[test.index], "+ injuries weighted by snaps (round 2)",
                                "best stats model", "A. player value (WAR-style)"))
            rows.append(compare(test, ref_p, wf(d, ref + snap + pv_cols).loc[test.index], "+ both",
                                "best stats model", "A. player value (WAR-style)"))
        rows.append(compare(test, mkt_p, wf(d, ["mkt_logit"] + pv_cols).loc[test.index],
                            "Closing line + injuries weighted by player value", "Closing line",
                            "A. player value (WAR-style)"))
    else:
        print("\nA. player value: skipped (no injury or play-by-play data)")

    # ---- F. injuries by position group
    ol_rows = []
    if pos_cols:
        d = base.dropna(subset=ref + pos_cols + ["mkt_logit"]).copy()
        hv = sorted(d["season"].unique())
        first = max(args.first_test, hv[min(2, len(hv) - 1)])
        test = d[d["season"] >= first]
        print(f"F. injuries by position: {len(test):,} test games ({first}-{last})")
        ref_p, mkt_p = wf(d, ref).loc[test.index], wf(d, ["mkt_logit"]).loc[test.index]
        sec = "F. injuries by position (O-line, defense)"
        rows.append(compare(test, ref_p, wf(d, ref + pos_cols).loc[test.index],
                            "+ O-line, D-line, LB, secondary, skill injuries", "best stats model", sec))
        if def_cols:
            rows.append(compare(test, ref_p, wf(d, ref + pos_cols + def_cols).loc[test.index],
                                "+ those + defenders weighted by plays made", "best stats model", sec))
        allinj = avail(d, pos_cols + def_cols + pv_cols)
        rows.append(compare(test, ref_p, wf(d, ref + allinj).loc[test.index], "+ every injury measure",
                            "best stats model", sec))
        rows.append(compare(test, mkt_p, wf(d, ["mkt_logit"] + pos_cols).loc[test.index],
                            "Closing line + position-group injuries", "Closing line", sec))
        rows.append(compare(test, mkt_p, wf(d, ["mkt_logit"] + allinj).loc[test.index],
                            "Closing line + every injury measure", "Closing line", sec))
        ol_rows = ol_cluster_bets(test)
    else:
        print("F. injuries by position: skipped (no injury or snap data)")

    # ---- B. weather, C. machine learning, D. upsets: every game with the core stats
    d = base.dropna(subset=ref + wx_cols + ["mkt_logit"]).copy()
    test = d[d["season"] >= args.first_test]
    print(f"B/C/D: {len(test):,} test games ({args.first_test}-{last})")
    ref_p, mkt_p = wf(d, ref).loc[test.index], wf(d, ["mkt_logit"]).loc[test.index]
    rows.append(compare(test, ref_p, wf(d, ref + wx_cols).loc[test.index], "+ weather (wind, cold, pass-heavy, dome teams)",
                        "best stats model", "B. weather"))
    rows.append(compare(test, mkt_p, wf(d, ["mkt_logit"] + wx_cols).loc[test.index], "Closing line + weather",
                        "Closing line", "B. weather"))

    seasons = range(args.first_test - 2, last + 1)
    gbm = walk_forward_gbm(d, everything, seasons, args.train_start)
    gbm_line = walk_forward_gbm(d, everything + ["mkt_logit"], seasons, args.train_start)
    d["gbm_logit"] = logit(gbm.clip(0.01, 0.99))
    stack = walk_forward_prob(d.dropna(subset=["gbm_logit"]), ["mkt_logit", "gbm_logit"],
                              range(args.first_test, last + 1), args.first_test - 2).reindex(d.index)
    rows.append(compare(test, ref_p, gbm.loc[test.index], f"Gradient-boosted trees, {len(everything)} stats",
                        "best stats model", "C. machine learning"))
    rows.append(compare(test, mkt_p, gbm_line.loc[test.index], "Trees with the closing line as one input",
                        "Closing line", "C. machine learning"))
    rows.append(compare(test, mkt_p, stack.loc[test.index], "Closing line + trees (stacked)", "Closing line",
                        "C. machine learning"))

    up = upset_table(test, ref_p.to_numpy(), "best stats model") + upset_table(test, gbm.loc[test.index].to_numpy(),
                                                                                 "gradient-boosted trees")
    cal = market_calibration(test)
    acc = {"Always pick the market favorite": ((mkt_p > 0.5) == (test["home_win"] == 1)).mean(),
           "Best stats model": ((ref_p > 0.5) == (test["home_win"] == 1)).mean(),
           "Gradient-boosted trees": ((gbm.loc[test.index] > 0.5) == (test["home_win"] == 1)).mean()}

    # ---- E. opening line
    if has_open:
        dd = base.dropna(subset=ref + ["spread_open", "mkt_prob_open"]).copy()
        dd["open_logit"] = logit(dd["mkt_prob_open"].astype(float))
        hv = sorted(dd["season"].unique())
        first = max(args.first_test, hv[min(2, len(hv) - 1)])
        tt = dd[dd["season"] >= first]
        if len(tt) > 200:
            print(f"E. opening line: {len(tt):,} test games")
            sea = range(first - 2, last + 1)
            open_p = walk_forward_prob(dd, ["open_logit"], sea, args.train_start).loc[tt.index]
            g2 = walk_forward_gbm(dd, everything, sea, args.train_start)
            dd["gbm_logit"] = logit(g2.clip(0.01, 0.99))
            for label, cols in [("player-value injuries", avail(dd, pv_cols)), ("weather", avail(dd, wx_cols)),
                                ("trees (every stat)", ["gbm_logit"])]:
                if cols:
                    sub = dd.dropna(subset=cols)
                    p = walk_forward_prob(sub, ["open_logit"] + cols, range(first, last + 1), args.train_start)
                    rows.append(compare(tt, open_p, p.reindex(tt.index), f"Opening line + {label}", "Opening line",
                                        "E. opening line"))
    else:
        print("E. opening line: skipped (no data/nfl.xlsx; see feature_lab2.py for where to get it)")

    # ---- report
    res = pd.DataFrame(rows)
    res.to_csv(out / "edge_lab_winners.csv", index=False)
    pd.DataFrame(up).to_csv(out / "edge_lab_upsets.csv", index=False)
    show = ["experiment", "compared_to", "games", "accuracy", "accuracy_change_pts", "log_loss_change_pct",
            "ci_low_pct", "ci_high_pct", "verdict"]
    for sec in res["section"].unique():
        print(f"\n=== {sec} ===")
        print(res.loc[res["section"] == sec, show].to_string(index=False))
    print("\nlog_loss_change_pct < 0 = better probabilities. HELPS/HURTS only when the whole 95% interval agrees.")
    print("\n=== D. picking winners straight up ===")
    for k, v in acc.items():
        print(f"  {k:<34} {100 * v:.1f}%")
    print("\n=== D. how honest is the market about underdogs? ===")
    print(cal.to_string(index=False))
    print("If 'underdogs_won' matches 'market_said', the market's upset odds are already right.")
    if up:
        print("\n=== D. upsets: betting the model's underdogs at the real closing moneyline ===")
        print(pd.DataFrame(up).to_string(index=False))
        print("Hitting upsets is easy (pick enough underdogs). It's an edge only if the ROI range is above zero.")
    if ol_rows:
        pd.DataFrame(ol_rows).to_csv(out / "edge_lab_oline.csv", index=False)
        print("\n=== F. betting against teams missing 2+ O-line starters (closing spread, -110; break-even 52.4%) ===")
        print(pd.DataFrame(ol_rows).to_string(index=False))
        print("If the market underrates O-line injuries, win_pct is above 52.4% and the injured team wins less than expected.")
    print(f"\nsaved output/edge_lab_*.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
