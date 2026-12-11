#!/usr/bin/env python3
"""Does a usage model (red-zone share, goal-line carries, target share, snaps) predict
touchdowns better than the simple expected-TD model? Walk-forward test on past seasons.

    python scripts/td_research.py                         # test 2022-2025, train from 2019
    python scripts/td_research.py --snaps                 # add snap share (nflverse snap counts)
    python scripts/td_research.py --test 2023 2024 2025 --train-start 2018
    python scripts/td_research.py --snaps --lab           # test extra stat groups on top of the usage model

For each test season S, models are trained only on seasons before S. Compared on the same
player-games: league-average baseline, xTD only (field-position-weighted opportunities),
usage logistic regression, usage gradient boosting. Lower Brier / log loss = better.
Also prints which features matter most (permutation importance) and saves per-game
predictions to output/td_research_preds.csv.

--lab adds one group of extra stats at a time to the usage model (air yards / aDOT / WOPR,
TDs over expected, season-long usage, team pass tendency and pace, opponent TDs allowed by
position, Next Gen Stats receiving and rushing) and reports whether each one improves the
predictions, with a 95% confidence interval. Saves output/td_lab.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import _download, load_games  # noqa: E402
from nflpred.metrics import paired_diff, verdict  # noqa: E402
from nflpred.td_features import build  # noqa: E402
from nflpred.td_model import TDModel, load_opportunities, load_roster  # noqa: E402

SNAPS_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.csv"


def metrics(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return {"brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}


def fit_models(train: pd.DataFrame, cols: list[str]):
    X, y = train[cols].fillna(0.0), train["scored"]
    xtd_cols = ["xtd_lambda", "implied"]
    m_xtd = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(train[xtd_cols].fillna(0.0), y)
    m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(X, y)
    m_gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=100,
                                           l2_regularization=1.0, random_state=0).fit(X, y)
    return {"base": float(y.mean()), "xtd": (m_xtd, xtd_cols), "usage_lr": (m_lr, cols), "usage_gbm": (m_gbm, cols)}


def predict(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["p_base"] = models["base"]
    for name in ("xtd", "usage_lr", "usage_gbm"):
        m, cols = models[name]
        out[f"p_{name}"] = m.predict_proba(df[cols].fillna(0.0))[:, 1]
    return out


def load_inputs(args):
    games = load_games(args.games)
    lo = args.train_start - 1
    hi = max(args.test)
    opps = pd.read_csv(args.opps) if args.opps else load_opportunities(range(lo, hi + 1))
    positions, snaps_rosters = None, None
    if args.positions:
        positions = pd.read_csv(args.positions)
    else:
        try:
            rosters = pd.concat([load_roster_full(s) for s in range(lo, hi + 1)], ignore_index=True)
            positions = rosters.rename(columns={"gsis_id": "player_id"})[["player_id", "position"]]
            if args.snaps:
                snaps = []
                for s in range(lo, hi + 1):
                    path = config.DATA_DIR / f"snap_counts_{s}.csv"
                    if not path.exists():
                        _download(SNAPS_URL.format(season=s), path)
                    snaps.append(pd.read_csv(path, low_memory=False))
                snaps_rosters = (pd.concat(snaps, ignore_index=True), rosters)
        except Exception as e:  # pragma: no cover - network
            print(f"(rosters/snaps unavailable: {e})")
    return games, opps, positions, snaps_rosters


def load_roster_full(season: int) -> pd.DataFrame:
    load_roster(season)  # downloads/caches
    r = pd.read_csv(config.DATA_DIR / f"roster_{season}.csv", low_memory=False)
    keep = [c for c in ["gsis_id", "pfr_id", "position", "full_name", "team"] if c in r]
    return r[keep]


def _gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=100,
                                          l2_regularization=1.0, random_state=0)


def run_lab(args, games, opps, positions, snaps_rosters):
    from nflpred.td_lab import add_lab_features, load_ngs, load_pbp_extras, td_injury_features
    seasons = range(args.train_start - 1, max(args.test) + 1)
    air = team = None
    if args.opps:
        print("(--opps given: skipping play-by-play extras)")
    else:
        try:
            air, team = load_pbp_extras(seasons)
        except Exception as e:  # pragma: no cover - network
            print(f"(play-by-play extras unavailable: {e})")
    inj = tgroups = None
    try:   # injury reports (2009+) and snap counts (2012+), for the injury groups
        from nflpred.context import injury_groups, load_injury_inputs
        inj, isnaps, irost = load_injury_inputs(seasons)
        tgroups = injury_groups(inj, isnaps, irost)
        print(f"injury reports: {len(inj):,} rows; position-group injuries for {len(tgroups):,} team-weeks")
    except Exception as e:  # pragma: no cover - network
        print(f"(injury data unavailable: {e})")
    ngs_rec = ngs_rush = None
    if not args.no_ngs:
        ngs_rec, ngs_rush = load_ngs("receiving"), load_ngs("rushing")
    allp, groups = [], {}
    for S in args.test:
        rates = TDModel().fit(opps[opps["season"] < S], games[games["season"] < S]).rates
        rows, cols = build(opps[opps["season"] <= S], games, rates, positions, snaps_rosters)
        rows = rows[rows["implied"].notna()]
        rows, groups = add_lab_features(rows, games, air, team, positions, ngs_rec, ngs_rush)
        if inj is not None and len(inj):
            rows, ig = td_injury_features(rows, inj, tgroups, positions)
            groups.update(ig)
        train = rows[(rows["season"] >= args.train_start) & (rows["season"] < S)]
        test = rows[rows["season"] == S]
        if train.empty or test.empty:
            continue
        out = test[["game_id", "season", "week", "player_id", "scored"]].copy()
        exps = {"Usage model (current)": cols}
        for label, g in groups.items():
            exps[f"+ {label}"] = cols + g
        exps["+ everything"] = cols + [c for g in groups.values() for c in g]
        for label, c in exps.items():
            m = _gbm().fit(train[c], train["scored"])
            out[label] = m.predict_proba(test[c])[:, 1]
        allp.append(out)
        print(f"  {S}: trained on {len(train):,} player-games, tested on {len(test):,}, {len(exps)} experiments")
    res = pd.concat(allp, ignore_index=True)
    res.to_csv(config.OUTPUT_DIR / "td_lab_preds.csv", index=False)
    y = res["scored"].to_numpy()
    wk = (res["season"].astype(str) + "-" + res["week"].astype(str)).to_numpy()

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    base = ll(res["Usage model (current)"].to_numpy())
    rows = []
    for label in [c for c in res.columns if c.startswith("+ ")]:
        new = ll(res[label].to_numpy())
        mean, lo, hi = paired_diff(new - base, wk)
        rows.append({"added to usage model": label[2:], "log_loss": round(new.mean(), 4),
                     "change_pct": round(100 * mean / base.mean(), 2),
                     "ci_low_pct": round(100 * lo / base.mean(), 2), "ci_high_pct": round(100 * hi / base.mean(), 2),
                     "verdict": verdict(lo, hi)})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.OUTPUT_DIR / "td_lab.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== TD lab: extra stats on top of the usage model ({len(res):,} player-games, "
          f"seasons {sorted(int(s) for s in res['season'].unique())}) ===")
    print(f"usage model log loss: {base.mean():.4f}")
    print(tab.to_string(index=False))
    print("\nchange_pct < 0 = better. HELPS/HURTS only when the whole 95% interval agrees.")
    print(f"saved {config.OUTPUT_DIR / 'td_lab.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    ap.add_argument("--train-start", type=int, default=2019)
    ap.add_argument("--snaps", action="store_true", help="add snap share (downloads nflverse snap counts)")
    ap.add_argument("--games")
    ap.add_argument("--opps", help="local opportunities csv (testing)")
    ap.add_argument("--positions", help="local player_id,position csv (testing)")
    ap.add_argument("--lab", action="store_true", help="test extra stat groups on top of the usage model")
    ap.add_argument("--no-ngs", action="store_true", help="skip Next Gen Stats in --lab")
    args = ap.parse_args()

    games, opps, positions, snaps_rosters = load_inputs(args)
    if args.lab:
        run_lab(args, games, opps, positions, snaps_rosters)
        return
    allp, imp_last = [], None
    for S in args.test:
        rates = TDModel().fit(opps[opps["season"] < S], games[games["season"] < S]).rates
        rows, cols = build(opps[opps["season"] <= S], games, rates, positions, snaps_rosters)
        rows = rows[rows["implied"].notna()]
        train = rows[(rows["season"] >= args.train_start) & (rows["season"] < S)]
        test = rows[rows["season"] == S]
        if train.empty or test.empty:
            continue
        models = fit_models(train, cols)
        pr = predict(models, test)
        allp.append(pd.concat([test[["game_id", "season", "week", "team", "player_id", "scored"]], pr], axis=1))
        print(f"  {S}: trained on {len(train):,} player-games, tested on {len(test):,}")
        if S == max(args.test):
            m, c = models["usage_gbm"]
            samp = test.sample(min(len(test), 8000), random_state=0)
            pi = permutation_importance(m, samp[c].fillna(0.0), samp["scored"], scoring="neg_log_loss",
                                        n_repeats=3, random_state=0)
            imp_last = pd.Series(pi.importances_mean, index=c).sort_values(ascending=False)

    res = pd.concat(allp, ignore_index=True)
    res.to_csv(config.OUTPUT_DIR / "td_research_preds.csv", index=False)
    names = {"p_base": "League average (baseline)", "p_xtd": "xTD only (current model)",
             "p_usage_lr": "Usage model, logistic", "p_usage_gbm": "Usage model, gradient boosting"}
    rows = []
    for col, label in names.items():
        m = metrics(res["scored"], res[col])
        rows.append({"model": label, **m})
    tab = pd.DataFrame(rows)
    base = tab.loc[0, "log_loss"]
    tab["log_loss_vs_baseline"] = (tab["log_loss"] / base - 1) * 100
    pd.set_option("display.width", 200)
    print(f"\n=== Touchdown models, out of sample ({len(res):,} player-games, seasons {sorted(int(s) for s in res['season'].unique())}) ===")
    print(tab.round(4).to_string(index=False))
    per = res.groupby("season").apply(lambda d: pd.Series({k: metrics(d["scored"], d[k])["log_loss"] for k in names}),
                                      include_groups=False)
    per.columns = [names[c].split(" (")[0] for c in per.columns]
    print("\nLog loss by season (lower is better):")
    print(per.round(4).to_string())
    best = min(("p_usage_lr", "p_usage_gbm"), key=lambda c: metrics(res["scored"], res[c])["log_loss"])
    res["bin"] = pd.cut(res[best], [0, .05, .1, .2, .3, .4, .5, .6, 1])
    cal = res.groupby("bin", observed=True).agg(n=("scored", "size"), predicted=(best, "mean"), actual=("scored", "mean"))
    print(f"\nCalibration of {names[best]} (percent):")
    print((cal.assign(predicted=cal["predicted"] * 100, actual=cal["actual"] * 100)).round(1).to_string())
    if imp_last is not None:
        print(f"\nWhat matters most ({max(args.test)}, gradient boosting; bigger = more useful):")
        print((imp_last * 1000).round(2).to_string())
    print("\nNext: python scripts/td_vs_market.py  (scores this model against sportsbook prices)")


if __name__ == "__main__":
    main()
