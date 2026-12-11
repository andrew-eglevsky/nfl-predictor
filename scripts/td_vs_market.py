#!/usr/bin/env python3
"""Head to head: our touchdown model vs the sportsbooks, on the same players in the same games.

    python scripts/td_vs_market.py                     # every saved snapshot in data/odds
    python scripts/td_vs_market.py --books draftkings,fanduel

Uses saved touchdown-odds snapshots: weekly ones from td_props.py / the app (free, they
accumulate as you go) and historical ones from fetch_historical_props.py (paid plan). Only
games already played are scored. For each player listed by the books:
    market chance  = no-vig consensus (Pinnacle's two-way price when posted)
    model chance   = usage model trained only on seasons before that game's season, using the
                     player's usage up to (not including) that game
Then: which is more accurate (Brier, log loss), and would betting the model's disagreements
at the best available price have made money?

Also scored: the model recalibrated on earlier weeks (its average chance nudged to match how
often players actually scored in the weeks before), and with --injuries the model with injury
features (teammates out and their freed-up touches, own O-line, opponent's defense).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402
from nflpred.props import consensus_fair, flatten_props  # noqa: E402
from nflpred.td_features import build, defense_allowed, latest_state  # noqa: E402
from nflpred.td_model import TDModel, implied_team_points, load_opportunities, load_roster, norm_name  # noqa: E402


def market_rows(files: list[str], books: list[str] | None) -> pd.DataFrame:
    frames = []
    for f in files:
        ev = json.loads(Path(f).read_text())
        wide = flatten_props(ev if isinstance(ev, list) else [ev])
        if wide.empty:
            continue
        w, _ = consensus_fair(wide)
        key = ["event_id", "commence_time", "home", "away", "player"]
        sharp = w[w["fair_source"] == "sharp"].groupby(key)["p_fair"].first()
        med = w.groupby(key)["p_book"].median()
        p = sharp.reindex(med.index).fillna(med).rename("p_market")
        pool = w[w["book"].isin(books)] if books else w
        best = (pool.dropna(subset=["price_yes"]).sort_values("price_yes", ascending=False)
                    .drop_duplicates(key).set_index(key)[["price_yes", "book"]])
        x = pd.concat([p, best], axis=1).reset_index()
        x["snapshot"] = Path(f).name
        frames.append(x)
    m = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    # if a game appears in several snapshots, keep the latest one (closest to kickoff)
    return m.sort_values("snapshot").drop_duplicates(["home", "away", "commence_time", "player"], keep="last")


def recalibrate(res: pd.DataFrame, col: str, min_rows: int = 200) -> pd.Series:
    """Shift each week's model chances (on the log-odds scale) so the average matches how often
    players actually scored in all EARLIER weeks. Weeks without enough history are left as is."""
    def lg(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    key = (res["season"] * 100 + res["week"]).to_numpy()
    out = res[col].to_numpy(dtype=float).copy()
    for k in np.unique(key):
        prev = key < k
        if prev.sum() < min_rows:
            continue
        shift = lg(res.loc[prev, "scored"].mean()) - lg(res.loc[prev, col].mean())
        now = key == k
        out[now] = 1 / (1 + np.exp(-(lg(out[now]) + shift)))
    return pd.Series(out, index=res.index)


def attach_games(m: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["date"] = pd.to_datetime(m["commence_time"], utc=True).dt.tz_convert("America/New_York").dt.date
    g = games[["game_id", "season", "week", "home_team", "away_team", "kickoff", "played"]].copy()
    g["date"] = g["kickoff"].dt.date
    return m.merge(g, left_on=["home", "away", "date"], right_on=["home_team", "away_team", "date"], how="inner")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", nargs="*", default=None, help="files (default: data/odds/props_*.json + hist/*.json)")
    ap.add_argument("--books", help="books you can bet at, for the betting test (default: all)")
    ap.add_argument("--games")
    ap.add_argument("--opps", help="local opportunities csv (testing)")
    ap.add_argument("--roster", help="local roster csv with player_id,full_name,team,position (testing)")
    ap.add_argument("--injuries", action="store_true",
                    help="also score the model with injury features (downloads nflverse injuries, snap counts)")
    args = ap.parse_args()

    files = args.snapshots or sorted(glob.glob(str(config.DATA_DIR / "odds" / "props_*.json")) +
                                     glob.glob(str(config.DATA_DIR / "odds" / "hist" / "*.json")))
    if not files:
        sys.exit("No touchdown-odds snapshots found. Run td_props.py (or the app's refresh) each week, "
                 "or fetch_historical_props.py.")
    books = [b.strip() for b in args.books.split(",")] if args.books else None
    games = load_games(args.games)
    m = attach_games(market_rows(files, books), games)
    if m.empty:
        sys.exit("Snapshots didn't match any games in the schedule.")
    seasons = sorted(m["season"].unique())
    lo = min(seasons) - 4
    opps = pd.read_csv(args.opps) if args.opps else load_opportunities(range(lo, max(seasons) + 1))

    # map names to player ids using that season's roster
    if args.roster:
        rost = pd.read_csv(args.roster).assign(season=int(max(seasons)))
        rost = pd.concat([rost.assign(season=s) for s in seasons])
    else:
        rost = pd.concat([load_roster(s).assign(season=s) for s in seasons], ignore_index=True)
    rost["key"] = rost["full_name"].map(norm_name)
    m["key"] = m["player"].map(norm_name)
    m = m.merge(rost[["season", "key", "player_id", "team", "position"]].drop_duplicates(["season", "key"]),
                on=["season", "key"], how="left")
    unmatched = int(m["player_id"].isna().sum())
    m = m[m["player_id"].notna()]

    played = m[m["played"]].copy()
    pending = int((~m["played"]).sum())
    if played.empty:
        sys.exit(f"{len(m)} player prices matched, but none of those games have been played yet. "
                 "Re-run after the games.")
    tds = opps.groupby(["game_id", "player_id"])["tds"].sum()
    played["scored"] = [int(tds.get((g, p), 0) > 0) for g, p in zip(played["game_id"], played["player_id"])]

    out = []
    pos = rost[["player_id", "position"]].drop_duplicates("player_id")
    inj = tgroups = None
    if args.injuries:
        from nflpred.context import injury_groups, load_injury_inputs
        print("injury reports and snap counts ...")
        try:
            inj, snaps, irost = load_injury_inputs(range(lo, max(seasons) + 1))
            tgroups = injury_groups(inj, snaps, irost)
        except Exception as e:  # pragma: no cover - network
            print(f"  (injuries unavailable: {e})")
    imp = implied_team_points(games)
    dfn = defense_allowed(opps, games)
    for S in sorted(played["season"].unique()):
        rates = TDModel().fit(opps[opps["season"] < S], games[games["season"] < S]).rates
        rows, cols = build(opps[opps["season"] <= S], games, rates, pos)
        rows = rows[rows["implied"].notna()]
        train = rows[(rows["season"] < S) & (rows["season"] >= S - 4)]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(
            train[cols].fillna(0.0), train["scored"])
        inj_cols, model_inj = [], None
        if inj is not None:
            from nflpred.td_lab import td_injury_features
            rows_i, ig = td_injury_features(rows, inj, tgroups, pos)
            inj_cols = [c for g in ig.values() for c in g]
            tr_i = rows_i[(rows_i["season"] < S) & (rows_i["season"] >= S - 4)]
            if inj_cols and len(tr_i):
                model_inj = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(
                    tr_i[cols + inj_cols].fillna(0.0), tr_i["scored"])
        feats = [c[4:] for c in cols if c.startswith("pre_") and c != "pre_games"]
        st = latest_state(rows, feats)
        x = played[played["season"] == S].sort_values("kickoff")
        x = pd.merge_asof(x, st.drop(columns="team").rename(columns={"kickoff": "state_time"}),
                          left_on="kickoff", right_on="state_time", by="player_id",
                          allow_exact_matches=False, direction="backward")
        for f in feats:
            x[f"pre_{f}"] = x[f"post_{f}"]
        x["pre_games"] = x["post_games"].clip(upper=10)
        x["team_g"] = x["team"].where((x["team"] == x["home"]) | (x["team"] == x["away"]))
        x = x.merge(imp.rename(columns={"team": "team_g"}), on=["game_id", "team_g"], how="left")
        x["opponent"] = np.where(x["team_g"] == x["home"], x["away"], x["home"])
        x = x.merge(dfn, left_on=["game_id", "opponent"], right_on=["game_id", "defense"], how="left")
        x["xtd_lambda"] = x["pre_xtd_share"].fillna(0) * x["implied"].fillna(22) / 7.0
        for k in ("RB", "WR", "TE", "QB"):
            if f"pos_{k}" in cols:
                x[f"pos_{k}"] = (x["position"] == k).astype(int)
        has = x["post_games"].notna() & x["implied"].notna()
        x.loc[has, "p_model"] = model.predict_proba(x.loc[has, cols].fillna(0.0))[:, 1]
        if model_inj is not None:
            x = x.reset_index(drop=True)
            xi, _ = td_injury_features(x.assign(team=x["team_g"].fillna(x["team"])), inj, tgroups, pos, history=rows)
            hi = has.reset_index(drop=True).to_numpy()
            x.loc[hi, "p_model_inj"] = model_inj.predict_proba(xi.loc[hi, cols + inj_cols].fillna(0.0))[:, 1]
        out.append(x)
    res = pd.concat(out, ignore_index=True)
    res = res[res["p_model"].notna() & res["p_market"].notna()]
    if res.empty:
        sys.exit("No player-games with both a model and a market chance.")
    res["p_blend"] = 0.5 * res["p_model"] + 0.5 * res["p_market"]
    res = res.sort_values("kickoff").reset_index(drop=True)
    res["p_model_recal"] = recalibrate(res, "p_model")
    res["p_blend_recal"] = 0.5 * res["p_model_recal"] + 0.5 * res["p_market"]
    has_inj = "p_model_inj" in res and res["p_model_inj"].notna().all()
    if has_inj:
        res["p_model_inj_recal"] = recalibrate(res, "p_model_inj")

    def score(col):
        p = np.clip(res[col], 1e-6, 1 - 1e-6)
        y = res["scored"]
        return pd.Series({"brier": np.mean((p - y) ** 2),
                          "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                          "avg_predicted": p.mean(), "actual_rate": y.mean()})

    cols_t = {"Market (no-vig)": "p_market", "Our model": "p_model", "50/50 blend": "p_blend",
              "Our model, recalibrated on earlier weeks": "p_model_recal", "50/50 blend, recalibrated": "p_blend_recal"}
    if has_inj:
        cols_t.update({"Our model + injuries": "p_model_inj", "Our model + injuries, recalibrated": "p_model_inj_recal"})
    tab = pd.DataFrame({k: score(v) for k, v in cols_t.items()}).T
    pd.set_option("display.width", 200)
    print(f"\n=== Touchdowns: model vs market ({len(res):,} player-games in "
          f"{res['game_id'].nunique()} games; {pending} pending, {unmatched} names unmatched) ===")
    print(tab.round(4).to_string())
    winner = tab["log_loss"].idxmin()
    print(f"\nMost accurate: {winner} (lower log loss).")

    rows = []
    for thr in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        b = res[(res["p_model"] - res["p_market"] >= thr) & res["price_yes"].notna() & (res["price_yes"] <= 11)]
        if b.empty:
            continue
        profit = np.where(b["scored"] == 1, b["price_yes"] - 1, -1.0)
        se = profit.std(ddof=1) / np.sqrt(len(profit)) if len(profit) > 1 else np.nan
        rows.append({"bet when model is ahead by": f"{thr:.0%}", "bets": len(b), "hit rate": b["scored"].mean(),
                     "ROI": profit.mean(), "ROI low 95%": profit.mean() - 1.96 * se,
                     "ROI high 95%": profit.mean() + 1.96 * se})
    if rows:
        bt = pd.DataFrame(rows)
        for c in ("hit rate", "ROI", "ROI low 95%", "ROI high 95%"):
            bt[c] = (bt[c] * 100).round(1)
        print("\nBetting the model's disagreements (Yes at the best price, odds up to +1000):")
        print(bt.to_string(index=False))
        print("An edge is real only if the whole 95% range is above zero, over hundreds of bets.")
    res.to_csv(config.OUTPUT_DIR / "td_vs_market.csv", index=False)
    print(f"\nsaved -> {config.OUTPUT_DIR / 'td_vs_market.csv'}")


if __name__ == "__main__":
    main()
