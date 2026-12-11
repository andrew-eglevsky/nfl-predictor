#!/usr/bin/env python3
"""Player impact ratings for EVERY player (QB to cornerback), and whether they improve the model.

    python3 scripts/player_impact.py

How each player is rated (regularized adjusted plus-minus, the method behind the best public
basketball player ratings):
  - nflverse participation data lists all 22 players on the field for every play (2016+).
  - Each play's expected points added (EPA) is credited to the 11 offensive players and charged
    to the 11 defenders, solving for every player at once, so a guard isn't rated up just
    because he blocks for a great QB: the QB's own effect is separated out.
  - Heavy shrinkage toward average (0): a player needs many snaps to earn a big rating.
  - Refit every week using ONLY plays before that week (last 3 seasons, older ones count less).
  Rating = EPA per play vs an average player at his spot. Impact per game = rating x the plays he
  is usually on the field for (about 60 a game for a full-time starter).

Then, for each game:
  lineup strength = sum over the team's players of (rating x usual snap share), leaving out
                    anyone listed Out or Doubtful that week
  injury impact   = the strength lost to those players
and the usual walk-forward tests: does it improve the best stats model, the closing line, and
the opening line (if data/nfl.xlsx is present)?

Outputs: output/player_impact_latest.csv (every player's current rating),
         output/player_impact_tests.csv, data/rapm_ratings.csv (weekly ratings, cached)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_lab import GROUPS, compare, logit, walk_forward_prob  # noqa: E402
from nflpred import config  # noqa: E402
from nflpred.backtest import tune_elo_params  # noqa: E402
from nflpred.context import POS_GROUP, PLAYERS_URL, _get, load_injury_inputs, load_openers, merge_openers  # noqa: E402
from nflpred.data import _download, load_games, load_team_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.teams import franchise  # noqa: E402

warnings.filterwarnings("ignore")

PART_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{season}.csv"
PBP_KEEP = {"game_id", "play_id", "season", "week", "posteam", "defteam", "epa", "pass", "rush", "qb_kneel", "qb_spike"}
REF_GROUPS = ["Elo", "QB-Elo (QB quality + QB changes)", "Points ratings", "Rest / travel / schedule",
              "EPA per play + success rate", "QB EPA per dropback"]
SEASON_WEIGHT = {0: 1.0, 1: 0.5, 2: 0.25}      # this season, last season, two seasons back
PLAYS_PER_GAME = 62.0
SEP = re.compile(r"[;,]")       # participation lists player ids separated by ';' (',' accepted too)


# --------------------------------------------------------------------------- data

def load_plays(seasons) -> pd.DataFrame:
    """Scrimmage plays with EPA and the 11 + 11 players on the field (cached per season)."""
    frames = []
    for s in seasons:
        cache = config.DATA_DIR / f"rapm_plays_{s}.csv"
        if cache.exists():
            frames.append(pd.read_csv(cache))
            continue
        ppath = config.DATA_DIR / f"pbp_participation_{s}.csv"
        raw = config.DATA_DIR / "pbp" / f"play_by_play_{s}.csv.gz"
        try:
            if not ppath.exists():
                _download(PART_URL.format(season=s), ppath)
            if not raw.exists():
                _download(config.PBP_URL.format(season=s), raw)
        except Exception as e:  # pragma: no cover - network / season not published
            print(f"  ({s}: participation or play-by-play unavailable: {e})")
            continue
        part = pd.read_csv(ppath, usecols=lambda c: c in {"nflverse_game_id", "old_game_id", "play_id",
                                                           "offense_players", "defense_players"}, low_memory=False)
        gid = "nflverse_game_id" if "nflverse_game_id" in part else "old_game_id"
        part = part.rename(columns={gid: "game_id"})[["game_id", "play_id", "offense_players", "defense_players"]]
        p = pd.read_csv(raw, usecols=lambda c: c in PBP_KEEP, low_memory=False)
        for c in ("pass", "rush", "qb_kneel", "qb_spike"):
            p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else 0
        p = p[p["epa"].notna() & ((p["pass"] == 1) | (p["rush"] == 1)) & (p["qb_kneel"] == 0) & (p["qb_spike"] == 0)]
        m = p.merge(part, on=["game_id", "play_id"], how="inner").dropna(subset=["offense_players", "defense_players"])
        m = m[["game_id", "season", "week", "posteam", "defteam", "epa", "offense_players", "defense_players"]]
        print(f"  {s}: {len(m):,} plays with all 22 players")
        m.to_csv(cache, index=False)
        frames.append(m)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def design(plays: pd.DataFrame):
    """Sparse matrix: one row per play; +1 in each offensive player's O column and each
    defender's D column. Returns (X, columns as (player, side) list)."""
    off = plays["offense_players"].astype(str).str.split(r"[;,]", regex=True)
    dfn = plays["defense_players"].astype(str).str.split(r"[;,]", regex=True)
    ids = {}
    rows, cols = [], []
    for side, lists in (("O", off), ("D", dfn)):
        for r, lst in enumerate(lists):
            for pid in lst:
                pid = pid.strip()
                if not pid or pid == "nan":
                    continue
                k = (pid, side)
                j = ids.setdefault(k, len(ids))
                rows.append(r)
                cols.append(j)
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(plays), len(ids)))
    return X, list(ids)


# --------------------------------------------------------------------------- ratings

def choose_alpha(X, y, season, week, first_season, candidates=(250, 500, 1000, 2000, 4000, 8000)) -> float:
    """Pick the shrinkage that best predicts the NEXT season's plays from the earlier ones."""
    tr = (season < first_season) & (season >= first_season - 3)
    te = (season == first_season)
    if tr.sum() < 5000 or te.sum() < 2000:
        return 2000.0
    best, best_mse = 2000.0, np.inf
    for a in candidates:
        m = Ridge(alpha=a, solver="lsqr").fit(X[tr], y[tr])
        mse = float(np.mean((m.predict(X[te]) - y[te]) ** 2))
        print(f"    shrinkage {a:>5}: next-season error {mse:.5f}")
        if mse < best_mse:
            best, best_mse = a, mse
    return best


def weekly_ratings(plays: pd.DataFrame, X, keys, weeks: list[tuple[int, int]], alpha: float) -> pd.DataFrame:
    """Ratings to use for each (season, week): fit on plays strictly before that week."""
    cache = config.DATA_DIR / f"rapm_ratings_a{alpha:g}.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["season", "week", "player", "side", "rating"])
    have = set(zip(done["season"], done["week"])) if len(done) else set()
    s_arr, w_arr, y = plays["season"].to_numpy(), plays["week"].to_numpy(), plays["epa"].to_numpy()
    key = s_arr * 100 + w_arr
    out = []
    todo = [sw for sw in weeks if sw not in have]
    for i, (S, W) in enumerate(todo):
        mask = (key < S * 100 + W) & (s_arr >= S - 2)
        if mask.sum() < 3000:
            continue
        wts = np.vectorize(SEASON_WEIGHT.get)(S - s_arr[mask])
        Xm = X[mask]
        m = Ridge(alpha=alpha, solver="lsqr").fit(Xm, y[mask], sample_weight=wts)
        used = Xm.getnnz(axis=0) > 0
        coef = m.coef_
        idx = np.flatnonzero(used)
        out.append(pd.DataFrame({"season": S, "week": W, "player": [keys[j][0] for j in idx],
                                 "side": [keys[j][1] for j in idx], "rating": coef[idx]}))
        if (i + 1) % 20 == 0:
            print(f"    rated {i + 1}/{len(todo)} weeks")
    if out:
        done = pd.concat([done] + out, ignore_index=True)
        done.to_csv(cache, index=False)
    return done


def snap_shares(plays: pd.DataFrame) -> pd.DataFrame:
    """Per team game: each player's usual share of snaps BEFORE that game (recent games count
    more; a missed game counts as zero, so injured or benched players fade out)."""
    from collections import Counter
    rows = []
    for side, col, team_col in (("O", "offense_players", "posteam"), ("D", "defense_players", "defteam")):
        cnt, team_plays, meta = Counter(), Counter(), {}
        for gid, sea, wk, tm, lst in plays[["game_id", "season", "week", team_col, col]].itertuples(index=False):
            team_plays[(gid, tm)] += 1
            meta[(gid, tm)] = (sea, wk)
            for pid in SEP.split(str(lst)):
                pid = pid.strip()
                if pid and pid != "nan":
                    cnt[(gid, tm, pid)] += 1
        c = pd.DataFrame([(g, t, pl, n) for (g, t, pl), n in cnt.items()], columns=["game_id", "team", "player", "n"])
        c["team_plays"] = [team_plays[(g, t)] for g, t in zip(c["game_id"], c["team"])]
        c["season"] = [meta[(g, t)][0] for g, t in zip(c["game_id"], c["team"])]
        c["week"] = [meta[(g, t)][1] for g, t in zip(c["game_id"], c["team"])]
        c["share"] = c["n"] / c["team_plays"]
        c["side"] = side
        rows.append(c)
    sh = pd.concat(rows, ignore_index=True)
    sh["team_fr"] = sh["team"].map(franchise)
    out = []
    for (tm, side), d in sh.groupby(["team_fr", "side"]):
        order = d[["game_id", "season", "week"]].drop_duplicates().sort_values(["season", "week"])
        wide = d.pivot_table(index="game_id", columns="player", values="share", aggfunc="sum").reindex(order["game_id"]).fillna(0.0)
        pre = wide.ewm(halflife=2.0).mean().shift(1)            # before each game
        last_seen = (wide > 0).cumsum().shift(1)                 # appeared before?
        pre = pre.where(last_seen > 0)
        long = pre.stack().rename("pre_share").reset_index()
        long = long[long["pre_share"] > 0.02]
        long = long.merge(order, on="game_id")
        long["team_fr"], long["side"] = tm, side
        out.append(long)
    res = pd.concat(out, ignore_index=True)
    # keep a player on a team's list only while that team is the last one he played for
    seen = sh[["player", "season", "week", "team_fr"]].drop_duplicates(["player", "season", "week"])
    seen = seen.assign(key=seen["season"] * 100 + seen["week"]).sort_values("key").rename(columns={"team_fr": "last_team"})
    res = res.assign(key=res["season"] * 100 + res["week"]).sort_values("key")
    res = pd.merge_asof(res, seen[["key", "player", "last_team"]], on="key", by="player", allow_exact_matches=False)
    return res[res["last_team"] == res["team_fr"]].drop(columns=["key", "last_team"]).reset_index(drop=True)


def lineup_features(games: pd.DataFrame, shares: pd.DataFrame, ratings: pd.DataFrame,
                    inj: pd.DataFrame) -> pd.DataFrame:
    """Per game (games' index), home minus away: lineup strength with injured players left out,
    split offense/defense, and the strength lost to the injury report. In points per game."""
    cols = ["lineup_net_diff", "lineup_off_diff", "lineup_def_diff", "lineup_injury_diff"]
    out = pd.DataFrame(index=games.index, columns=cols, dtype=float)
    r = ratings.copy()
    r["good"] = np.where(r["side"] == "D", -r["rating"], r["rating"])    # + = helps his team
    x = shares.merge(r[["season", "week", "player", "side", "good"]], on=["season", "week", "player", "side"], how="inner")
    x["out"] = False
    if len(inj):
        i = inj.copy()
        i["status"] = i.get("report_status", pd.Series("", index=i.index)).astype(str).str.strip().str.lower()
        for c in ("season", "week"):
            i[c] = pd.to_numeric(i[c], errors="coerce")
        i = i[i["status"].isin(["out", "doubtful"]) & i["gsis_id"].notna()].dropna(subset=["season", "week"])
        outset = set(zip(i["season"].astype(int), i["week"].astype(int), i["gsis_id"].astype(str)))
        x["out"] = [(int(a), int(b), str(c)) in outset for a, b, c in zip(x["season"], x["week"], x["player"])]
    x["v"] = x["pre_share"] * x["good"] * PLAYS_PER_GAME
    k = ["season", "week", "team_fr"]
    full = x.groupby(k)["v"].sum()
    avail_side = x[~x["out"]].groupby(k + ["side"])["v"].sum().unstack("side").reindex(full.index).fillna(0.0)
    t = pd.DataFrame({"off": avail_side["O"] if "O" in avail_side else 0.0,
                      "def": avail_side["D"] if "D" in avail_side else 0.0}, index=full.index)
    t["lost"] = full - (t["off"] + t["def"])
    t = t.reset_index()
    gg = games[["season", "week", "home_fr", "away_fr"]]
    h = gg.merge(t, left_on=["season", "week", "home_fr"], right_on=["season", "week", "team_fr"], how="left")
    a = gg.merge(t, left_on=["season", "week", "away_fr"], right_on=["season", "week", "team_fr"], how="left")
    ok = (h["off"].notna() & a["off"].notna()).to_numpy()
    out["lineup_off_diff"] = np.where(ok, h["off"] - a["off"], np.nan)
    out["lineup_def_diff"] = np.where(ok, h["def"] - a["def"], np.nan)
    out["lineup_net_diff"] = out["lineup_off_diff"] + out["lineup_def_diff"]
    out["lineup_injury_diff"] = np.where(ok, h["lost"] - a["lost"], np.nan)
    return out


def impact_table(ratings: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Every player in the latest weekly fit: rating, name, position and impact per game."""
    lk = ratings["season"] * 100 + ratings["week"]
    last = ratings[lk == lk.max()]
    sh = shares.sort_values(["season", "week"]).groupby(["player", "side"]).tail(1)[["player", "side", "pre_share", "team_fr"]]
    t = last.merge(sh, on=["player", "side"], how="left")
    try:
        pl = _get(PLAYERS_URL, config.DATA_DIR / "players.csv")
        name = next((c for c in ("display_name", "full_name", "football_name") if c in pl), None)
        pos = next((c for c in ("position", "position_group") if c in pl), None)
        info = pl[["gsis_id"] + [c for c in (name, pos) if c]].rename(columns={"gsis_id": "player", name: "name", pos: "position"})
        t = t.merge(info.drop_duplicates("player"), on="player", how="left")
    except Exception:
        t["name"], t["position"] = t["player"], ""
    t["good_per_play"] = np.where(t["side"] == "D", -t["rating"], t["rating"])
    t["impact_pts_per_game"] = t["good_per_play"] * t["pre_share"].fillna(0) * PLAYS_PER_GAME
    t["impact_if_every_snap"] = t["good_per_play"] * PLAYS_PER_GAME
    t["group"] = t["position"].astype(str).str.upper().map(POS_GROUP).fillna("other")
    return t.sort_values("impact_pts_per_game", ascending=False)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games")
    ap.add_argument("--team-games")
    ap.add_argument("--openers")
    ap.add_argument("--first-season", type=int, default=2016, help="first season with participation data")
    ap.add_argument("--first-rated", type=int, default=2018, help="first season to rate games (needs 2 earlier seasons)")
    ap.add_argument("--alpha", type=float, default=None, help="shrinkage (default: chosen on held-out plays)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)

    games = load_games(args.games)
    last = int(games.loc[games["played"], "season"].max())
    seasons = list(range(args.first_season, last + 1))
    print(f"participation + play-by-play {seasons[0]}-{seasons[-1]} (cached after the first run) ...")
    plays = load_plays(seasons)
    if plays.empty:
        sys.exit("No participation data available.")
    have = sorted(plays["season"].unique())
    print(f"  {len(plays):,} plays, seasons {have[0]}-{have[-1]}")
    sample = str(plays["offense_players"].iloc[0])
    if len(SEP.split(sample)) < 5:
        print(f"  (warning: participation player lists look unusual, e.g. {sample[:80]!r})")
    X, keys = design(plays)
    print(f"  {X.shape[1]:,} player ratings to solve (offense and defense)")
    y = plays["epa"].to_numpy()
    alpha = args.alpha or choose_alpha(X, y, plays["season"].to_numpy(), plays["week"].to_numpy(),
                                       max(have[0] + 2, args.first_rated))
    print(f"  shrinkage: {alpha:g}")
    g2 = games[games["season"] >= args.first_rated]
    played_w = set(zip(g2.loc[g2["played"], "season"], g2.loc[g2["played"], "week"]))
    upcoming = g2[~g2["played"]].sort_values("kickoff")[["season", "week"]].head(1)
    weeks = sorted({(int(s), int(w)) for s, w in played_w | set(zip(upcoming["season"], upcoming["week"]))})
    print(f"rating players week by week ({len(weeks)} weeks; cached after the first run) ...")
    ratings = weekly_ratings(plays, X, keys, weeks, alpha)
    shares = snap_shares(plays)

    inj = pd.DataFrame()
    try:
        inj, _, _ = load_injury_inputs(range(args.first_rated, last + 1))
    except Exception as e:  # pragma: no cover - network
        print(f"  (injury reports unavailable: {e})")
    imp = impact_table(ratings, shares)
    imp.to_csv(out / "player_impact_latest.csv", index=False)

    # ---- tests
    if args.team_games:
        tg = pd.read_csv(args.team_games)
    else:
        tg = load_team_games([s for s in sorted(games.loc[games["played"], "season"].unique()) if s >= 2006])
    pfile = out / "params.json"
    if pfile.exists():
        prm = json.loads(pfile.read_text())
        elo_p, qb_p = prm["elo"], prm["qbelo"]
    else:
        elo_p, qb_p = tune_elo_params(games, verbose=False)
    df = build_features(games, tg, elo_params=elo_p, qbelo_params=qb_p)
    for c in ("home_fr", "away_fr"):
        if c not in df:
            df[c] = games[c]
    df = df.join(lineup_features(games, shares, ratings, inj))
    has_open = False
    try:
        op = load_openers(args.openers)
        if op is not None:
            df = df.join(merge_openers(games, op))
            has_open = df["spread_open"].notna().sum() > 300
    except Exception as e:
        print(f"  (opening lines skipped: {type(e).__name__}: {e})")

    ref = [c for g in REF_GROUPS for c in GROUPS[g] if c in df.columns and df[c].notna().mean() > 0.3]
    lu = ["lineup_net_diff", "lineup_off_diff", "lineup_def_diff"]
    li = ["lineup_injury_diff"]
    base = df[df["played"] & (df["home_win"] != 0.5)].copy()
    base["mkt_logit"] = logit(base["mkt_prob"])
    base["wk"] = base["season"].astype(str) + "-" + base["week"].astype(str)
    d = base.dropna(subset=ref + lu + li + ["mkt_logit"]).copy()
    hv = sorted(d["season"].unique())
    rows = []
    if len(hv) >= 3:
        first = hv[2]
        test = d[d["season"] >= first]
        sea = range(hv[1], last + 1)
        wf = lambda cols, dd=d: walk_forward_prob(dd, cols, sea, hv[0]).loc[test.index]  # noqa: E731
        print(f"\ntests: {len(test):,} games ({first}-{last}); models learn from {hv[0]} on")
        ref_p, mkt_p = wf(ref), wf(["mkt_logit"])
        sec = "Player impact ratings"
        rows.append(compare(test, wf(["elo_spread"]) if "elo_spread" in d else ref_p, wf(lu), "Lineup strength alone",
                            "Elo alone", sec))
        rows.append(compare(test, ref_p, wf(ref + lu), "+ lineup strength (injured players left out)",
                            "best stats model", sec))
        rows.append(compare(test, ref_p, wf(ref + li), "+ injury impact only", "best stats model", sec))
        rows.append(compare(test, ref_p, wf(ref + lu + li), "+ both", "best stats model", sec))
        rows.append(compare(test, mkt_p, wf(["mkt_logit"] + lu + li), "Closing line + lineup strength + injury impact",
                            "Closing line", sec))
        if has_open:
            dd = base.dropna(subset=lu + li + ["spread_open", "mkt_prob_open"]).copy()
            dd["open_logit"] = logit(dd["mkt_prob_open"].astype(float))
            tt = dd[dd["season"] >= first]
            if len(tt) > 200:
                op_p = walk_forward_prob(dd, ["open_logit"], sea, hv[0]).loc[tt.index]
                np_ = walk_forward_prob(dd, ["open_logit"] + lu + li, sea, hv[0]).loc[tt.index]
                rows.append(compare(tt, op_p, np_, "Opening line + lineup strength + injury impact", "Opening line",
                                    "Opening line"))
    else:
        print("\nnot enough seasons with ratings for the tests")
    res = pd.DataFrame(rows)
    res.to_csv(out / "player_impact_tests.csv", index=False)

    # ---- report
    show = ["name", "position", "team_fr", "impact_pts_per_game", "impact_if_every_snap", "pre_share"]
    print("\n=== Top players by impact (points per game vs an average player, at their usual snap share) ===")
    for grp, label in (("qb", "Quarterbacks"), ("skill", "RB / WR / TE"), ("ol", "Offensive line"),
                       ("dl", "Defensive line"), ("lb", "Linebackers"), ("db", "Secondary")):
        g = imp[imp["group"] == grp].head(8)
        if len(g):
            print(f"\n{label}")
            print(g[show].round(2).to_string(index=False))
    if len(res):
        cols = ["experiment", "compared_to", "games", "accuracy", "accuracy_change_pts", "log_loss_change_pct",
                "ci_low_pct", "ci_high_pct", "verdict"]
        print("\n=== Do the ratings improve predictions? ===")
        print(res[cols].to_string(index=False))
        print("log_loss_change_pct < 0 = better probabilities. HELPS/HURTS only when the whole 95% interval agrees.")
    print(f"\nsaved output/player_impact_latest.csv (every player), output/player_impact_tests.csv  "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
