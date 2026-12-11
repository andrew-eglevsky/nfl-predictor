#!/usr/bin/env python3
"""Feature lab: do the "advanced" stats actually make the predictions better?

Every test is walk-forward: for each season, fit only on earlier seasons, predict that season,
and score every experiment on exactly the same games. Differences come with a 95% confidence
interval (clustered by week), so "it helped" means the whole interval is on the good side.

    python3 scripts/feature_lab.py                       # downloads play-by-play 2006+ (first run is slow)
    python3 scripts/feature_lab.py --first-test 2015     # shorter test period
    python3 scripts/feature_lab.py --games data/synthetic/games.csv --team-games data/synthetic/team_games.csv

Three questions:
  A. Without the betting line: does each group of stats help pick winners?
  B. On top of the closing line: does anything sharpen the market's win probability?
     (this is the one that matters for making money - if a stat can't improve on the line,
      it can't find bets the line has wrong)
  C. Against the spread and the total: when the model disagrees with the line, who covers?

Stats tested (all opponent-adjusted, time-decayed team ratings fit before each week):
  EPA per play (overall/pass/rush), success rate, QB EPA per dropback, early-down EPA,
  garbage-time-filtered EPA (win prob 10-90%), explosive-play rate, turnover rate, CPOE,
  pass rate over expected, points per drive - plus Elo, QB-Elo, points ratings, rest/travel.

Outputs: output/feature_lab_winners.csv, output/feature_lab_ats.csv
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.backtest import tune_elo_params  # noqa: E402
from nflpred.data import load_games, load_team_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.metrics import paired_diff, verdict  # noqa: E402

warnings.filterwarnings("ignore")

GROUPS = {
    "Elo": ["elo_spread"],
    "QB-Elo (QB quality + QB changes)": ["qbelo_elo_spread", "qb_elo_diff", "qb_change_diff", "qb_rookie_diff"],
    "Points ratings": ["sr_margin", "sr_net_diff"],
    "Rest / travel / schedule": ["rest_diff", "home_bye", "away_bye", "home_short", "away_short",
                                 "travel_1000km", "tz_shift", "west_early_east", "div_game", "neutral", "playoff"],
    "EPA per play + success rate": ["epa_net_diff", "pass_epa_net_diff", "rush_epa_net_diff", "success_net_diff"],
    "QB EPA per dropback": ["qb_epa_diff"],
    "Early-down EPA": ["early_epa_net_diff"],
    "Garbage-time-filtered EPA": ["neutral_epa_net_diff"],
    "Explosive-play rate": ["explosive_net_diff"],
    "Turnover rate": ["turnover_net_diff"],
    "CPOE (QB accuracy)": ["cpoe_net_diff"],
    "Pass rate over expected": ["proe_net_diff"],
    "Points per drive": ["ppd_net_diff"],
}
BASIC = ["Elo", "QB-Elo (QB quality + QB changes)", "Points ratings", "Rest / travel / schedule"]
PBP_CLASSIC = ["EPA per play + success rate", "QB EPA per dropback"]
ADVANCED = ["Early-down EPA", "Garbage-time-filtered EPA", "Explosive-play rate", "Turnover rate",
            "CPOE (QB accuracy)", "Pass rate over expected", "Points per drive"]
TOTAL_FEATS = ["sr_total", "epa_off_sum", "wind", "cold", "indoors", "div_game", "playoff"]


def feats(groups):
    return [c for g in groups for c in GROUPS[g]]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def walk_forward_prob(df, cols, seasons, train_start, C=0.5):
    """Logistic regression on `cols`; returns out-of-sample home-win probability per row."""
    out = pd.Series(np.nan, index=df.index)
    for S in seasons:
        tr = df[(df["season"] >= train_start) & (df["season"] < S)].dropna(subset=cols)
        te = df[df["season"] == S].dropna(subset=cols)
        if te.empty or len(tr) < 200:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        m.fit(tr[cols], tr["home_win"].astype(int))
        out.loc[te.index] = m.predict_proba(te[cols])[:, 1]
    return out


def walk_forward_reg(df, cols, target, seasons, train_start, alpha=10.0):
    out = pd.Series(np.nan, index=df.index)
    for S in seasons:
        tr = df[(df["season"] >= train_start) & (df["season"] < S)].dropna(subset=cols + [target])
        te = df[df["season"] == S].dropna(subset=cols)
        if te.empty or len(tr) < 200:
            continue
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        m.fit(tr[cols], tr[target])
        out.loc[te.index] = m.predict(te[cols])
    return out


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def compare(df, base_p, new_p, label, ref_label, section):
    base_p, new_p = np.asarray(base_p, float), np.asarray(new_p, float)
    ok = np.isfinite(base_p) & np.isfinite(new_p)
    if not ok.all():
        print(f"  ({label}: {int((~ok).sum())} games without a prediction left out)")
        df, base_p, new_p = df[ok], base_p[ok], new_p[ok]
    y = df["home_win"].to_numpy()
    lb, ln = logloss(y, base_p), logloss(y, new_p)
    mean, lo, hi = paired_diff(ln - lb, df["wk"].to_numpy())
    acc_b = ((base_p > 0.5) == (y == 1)).mean()
    acc_n = ((new_p > 0.5) == (y == 1)).mean()
    return dict(section=section, experiment=label, compared_to=ref_label, games=len(df),
                accuracy=round(100 * acc_n, 2), accuracy_change_pts=round(100 * (acc_n - acc_b), 2),
                log_loss=round(ln.mean(), 4), log_loss_change_pct=round(100 * mean / lb.mean(), 2),
                ci_low_pct=round(100 * lo / lb.mean(), 2), ci_high_pct=round(100 * hi / lb.mean(), 2),
                verdict=verdict(lo, hi))


def ats_record(df, pred, line, actual, thresholds=(0.0, 1.0, 2.0, 3.0)):
    """Bet the side the model prefers vs the line when |pred - line| >= threshold. -110 pricing."""
    rows = []
    edge = pred - line
    for t in thresholds:
        pick = np.sign(edge) * (np.abs(edge) >= max(t, 1e-9))
        res = np.sign(actual - line)          # +1 home/over covers, -1 away/under, 0 push
        bet = pick != 0
        w = int(((pick == res) & bet & (res != 0)).sum())
        l_ = int(((pick == -res) & bet & (res != 0)).sum())
        p_ = int((bet & (res == 0)).sum())
        n = w + l_
        wr = w / n if n else np.nan
        se = np.sqrt(wr * (1 - wr) / n) if n else np.nan
        roi = (w * (100 / 110) - l_) / (n + p_) if n else np.nan
        rows.append(dict(min_disagreement=t, bets=n + p_, wins=w, losses=l_, pushes=p_,
                         win_pct=round(100 * wr, 1) if n else np.nan,
                         ci_low=round(100 * (wr - 1.96 * se), 1) if n else np.nan,
                         ci_high=round(100 * (wr + 1.96 * se), 1) if n else np.nan,
                         roi_pct=round(100 * roi, 1) if n else np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", help="local games.csv (default: download/cached nflverse file)")
    ap.add_argument("--team-games", help="local per-team-game stats csv instead of downloading play-by-play")
    ap.add_argument("--pbp-start", type=int, default=2006, help="first play-by-play season to use")
    ap.add_argument("--train-start", type=int, default=2008)
    ap.add_argument("--first-test", type=int, default=2012)
    ap.add_argument("--last-test", type=int, default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    games = load_games(args.games, refresh=args.refresh)
    last = args.last_test or int(games.loc[games["played"], "season"].max())
    if args.team_games:
        tg = pd.read_csv(args.team_games)
    else:
        seasons = [s for s in sorted(games.loc[games["played"], "season"].unique()) if s >= args.pbp_start]
        print(f"play-by-play {seasons[0]}-{seasons[-1]} (downloads once, then cached in data/pbp) ...")
        tg = load_team_games(seasons, refresh=args.refresh)
    print(f"team-games: {len(tg)}")

    pfile = out / "params.json"
    if pfile.exists():
        prm = json.loads(pfile.read_text())
        elo_p, qb_p = prm["elo"], prm["qbelo"]
        print(f"Elo params from {pfile}")
    else:
        print("tuning Elo on 2002-2009 ...")
        elo_p, qb_p = tune_elo_params(games, verbose=False)
    print("building features (refits every rating before every week - a few minutes) ...")
    df = build_features(games, tg, elo_params=elo_p, qbelo_params=qb_p)

    all_feats = [c for g in GROUPS for c in GROUPS[g]]
    missing = [c for c in all_feats if c not in df.columns or df[c].notna().mean() < 0.3]
    if missing:
        print(f"  not available in this data (skipped): {missing}")
    for g in list(GROUPS):
        GROUPS[g] = [c for c in GROUPS[g] if c not in missing]
        if not GROUPS[g]:
            del GROUPS[g]
    adv = [g for g in ADVANCED if g in GROUPS]
    classic = [g for g in PBP_CLASSIC if g in GROUPS]
    basic = [g for g in BASIC if g in GROUPS]
    all_feats = [c for g in GROUPS for c in GROUPS[g]]

    d = df[df["played"] & (df["home_win"] != 0.5) & (df["season"] >= args.train_start)].copy()
    d["mkt_logit"] = logit(d["mkt_prob"])
    need = all_feats + ["mkt_logit", "spread_line", "total_line", "result"]
    d = d.dropna(subset=need)
    d["wk"] = d["season"].astype(str) + "-" + d["week"].astype(str)
    d["total_actual"] = d["home_score"] + d["away_score"]
    seasons = range(args.first_test, last + 1)
    test = d[d["season"] >= args.first_test]
    print(f"\ntest games: {len(test)} ({args.first_test}-{last}); every experiment scored on these same games\n")

    def P(cols):
        return walk_forward_prob(d, cols, seasons, args.train_start).loc[test.index].to_numpy()

    rows = []
    # ---- A. without the betting line: build the model up one group at a time
    ladder = [(basic[:1], "Elo only")]
    for i in range(1, len(basic)):
        ladder.append((basic[:i + 1], f"+ {basic[i]}"))
    if classic:
        ladder.append((basic + classic, "+ EPA, success rate, QB EPA"))
    if adv:
        ladder.append((basic + classic + adv, "+ all advanced stats"))
    prev_p, prev_label = None, None
    cache = {}
    for groups, label in ladder:
        p = P(feats(groups))
        cache[label] = p
        if prev_p is not None:
            rows.append(compare(test, prev_p, p, label, prev_label, "A. no betting line: build-up"))
        prev_p, prev_label = p, label
    # each advanced stat added alone to the classic play-by-play model
    ref_label = "+ EPA, success rate, QB EPA" if classic else ladder[-1][1]
    ref_p = cache[ref_label]
    ref_groups = basic + classic
    for g in adv:
        rows.append(compare(test, ref_p, P(feats(ref_groups + [g])), f"+ {g} (alone)", ref_label,
                            "A. no betting line: one stat at a time"))

    # ---- B. on top of the closing line
    mkt_p = P(["mkt_logit"])
    raw_mkt = test["mkt_prob"].to_numpy()
    rows.append(compare(test, raw_mkt, mkt_p, "Market, recalibrated", "Market as posted", "B. on top of the line"))
    for g in GROUPS:
        rows.append(compare(test, mkt_p, P(["mkt_logit"] + GROUPS[g]), f"Market + {g}", "Market",
                            "B. on top of the line"))
    if classic:
        rows.append(compare(test, mkt_p, P(["mkt_logit"] + feats(classic)), "Market + EPA, success, QB EPA",
                            "Market", "B. on top of the line"))
    if adv:
        rows.append(compare(test, mkt_p, P(["mkt_logit"] + feats(adv)), "Market + all advanced", "Market",
                            "B. on top of the line"))
    rows.append(compare(test, mkt_p, P(["mkt_logit"] + all_feats), "Market + everything", "Market",
                        "B. on top of the line"))
    res = pd.DataFrame(rows)
    res.to_csv(out / "feature_lab_winners.csv", index=False)

    # ---- C. against the spread / total
    ats = []
    stat_sets = {"EPA, success, QB EPA": feats(classic), "all advanced": feats(adv),
                 "everything": all_feats}
    for name, cols in stat_sets.items():
        if not cols:
            continue
        pred = walk_forward_reg(d, ["spread_line"] + cols, "result", seasons, args.train_start).loc[test.index]
        for r in ats_record(test, pred.to_numpy(), test["spread_line"].to_numpy(), test["result"].to_numpy()):
            ats.append(dict(bet="spread", model=f"line + {name}", **r))
    tcols = [c for c in TOTAL_FEATS if c in d.columns and d[c].notna().all()]
    if tcols:
        pred = walk_forward_reg(d, ["total_line"] + tcols, "total_actual", seasons, args.train_start).loc[test.index]
        for r in ats_record(test, pred.to_numpy(), test["total_line"].to_numpy(), test["total_actual"].to_numpy()):
            ats.append(dict(bet="total (over/under)", model="line + " + ", ".join(tcols), **r))
    ats = pd.DataFrame(ats)
    ats.to_csv(out / "feature_lab_ats.csv", index=False)

    # ---- report
    show = ["experiment", "compared_to", "accuracy", "accuracy_change_pts", "log_loss_change_pct",
            "ci_low_pct", "ci_high_pct", "verdict"]
    for sec in res["section"].unique():
        print(f"=== {sec} ===")
        print(res.loc[res["section"] == sec, show].to_string(index=False))
        print()
    print("log_loss_change_pct < 0 = better probabilities. HELPS/HURTS only when the whole 95% interval agrees.\n")
    print("=== C. betting the model's side vs the line (-110; break-even 52.4%) ===")
    print(ats.to_string(index=False))
    print("\nwind is the measured game-day wind, so the totals row is optimistic for bets placed days ahead.")
    print(f"\nsaved {out / 'feature_lab_winners.csv'} and {out / 'feature_lab_ats.csv'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
