#!/usr/bin/env python3
"""Feature lab, round 2: what the team ratings don't see, the opening line, and weak spots.

    python3 scripts/feature_lab2.py          # downloads injuries, snap counts, rosters, officials,
                                             # and the free opening-line file (aussportsbetting nfl.xlsx)

New stats (walk-forward, same games, 95% interval clustered by week, as in feature_lab.py):
  special teams EPA, sack rate, penalty yards, 4th-down aggressiveness, drives and plays per game,
  injuries (snap-weighted starters out on offense/defense, questionable players), referee tendency.

Sections:
  A. Without the betting line: does each new stat help the best stats model?
  B. On top of the closing line: does it sharpen the market?
  D. The OPENING line (what you can bet early in the week):
       - do stats improve the opening line?
       - does the model predict which way the line will move (closing line value)?
       - betting the model's side at the opening number: record and how often the line moved our way
  E. Spots where Vegas might be weaker (weeks 1-4, QB changes, playoffs, big spreads, prime time)
  F. Totals: pace (drives/plays), points per drive, pass rate, referee tendency

Outputs: output/feature_lab2_*.csv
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_lab import (GROUPS, ats_record, compare, logit, walk_forward_prob,  # noqa: E402
                         walk_forward_reg)
from nflpred import config  # noqa: E402
from nflpred.backtest import tune_elo_params  # noqa: E402
from nflpred.context import (injury_features, load_injury_inputs, load_openers,  # noqa: E402
                             merge_openers, referee_features)
from nflpred.data import load_games, load_team_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402
from nflpred.metrics import paired_diff, verdict  # noqa: E402

warnings.filterwarnings("ignore")

NEW = {
    "Special teams (kicks, punts, returns)": ["st_epa_net_diff"],
    "Sack rate (O-line vs pass rush)": ["sack_rate_net_diff"],
    "Penalty yards": ["penalty_net_diff"],
    "4th-down aggressiveness": ["go_rate_net_diff"],
    "Drives and plays per game": ["drives_net_diff", "plays_net_diff"],
    "Injuries: starters out (off/def)": ["inj_off_diff", "inj_def_diff"],
    "Injuries: questionable players": ["inj_q_diff"],
}
REF_GROUPS = ["Elo", "QB-Elo (QB quality + QB changes)", "Points ratings", "Rest / travel / schedule",
              "EPA per play + success rate", "QB EPA per dropback"]
OLD_ADV = ["Early-down EPA", "Garbage-time-filtered EPA", "Explosive-play rate", "Turnover rate",
           "CPOE (QB accuracy)", "Pass rate over expected", "Points per drive"]
TOTALS_BASE = ["sr_total", "epa_off_sum", "wind", "cold", "indoors"]
TOTALS_NO_WX = ["sr_total", "epa_off_sum", "indoors"]   # what you know days ahead (no game-day wind/temp)
TOTALS_PACE = ["drives_sum", "plays_sum", "ppd_sum", "proe_sum", "explosive_sum"]


def avail(df, cols):
    return [c for c in cols if c in df.columns and df[c].notna().mean() > 0.3]


def segment_masks(t: pd.DataFrame) -> dict:
    qb_change = (t.get("qbelo_qb_home_change", 0).fillna(0) != 0) | (t.get("qbelo_qb_away_change", 0).fillna(0) != 0)
    hour = t["kickoff"].dt.hour
    return {
        "Weeks 1-4": (t["week"] <= 4) & (t["playoff"] == 0),
        "Weeks 5-16": (t["week"].between(5, 16)) & (t["playoff"] == 0),
        "Weeks 17-18": (t["week"] >= 17) & (t["playoff"] == 0),
        "Playoffs": t["playoff"] == 1,
        "New starting QB (either team)": qb_change,
        "Spread 7+": t["spread_line"].abs() >= 7,
        "Prime time (7pm ET or later)": hour >= 19,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games")
    ap.add_argument("--team-games")
    ap.add_argument("--openers", help="path to aussportsbetting nfl.xlsx (default data/nfl.xlsx, downloaded if missing)")
    ap.add_argument("--no-context", action="store_true", help="skip injuries/officials downloads (testing)")
    ap.add_argument("--pbp-start", type=int, default=2006)
    ap.add_argument("--train-start", type=int, default=2012)
    ap.add_argument("--first-test", type=int, default=2014)
    ap.add_argument("--last-test", type=int, default=None)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)

    games = load_games(args.games)
    last = args.last_test or int(games.loc[games["played"], "season"].max())
    if args.team_games:
        tg = pd.read_csv(args.team_games)
    else:
        seasons = [s for s in sorted(games.loc[games["played"], "season"].unique()) if s >= args.pbp_start]
        print(f"play-by-play {seasons[0]}-{seasons[-1]} (cached after the first run) ...")
        tg = load_team_games(seasons)
    pfile = out / "params.json"
    if pfile.exists():
        prm = json.loads(pfile.read_text())
        elo_p, qb_p = prm["elo"], prm["qbelo"]
    else:
        elo_p, qb_p = tune_elo_params(games, verbose=False)
    print("building features ...")
    df = build_features(games, tg, elo_params=elo_p, qbelo_params=qb_p)

    if not args.no_context:
        print("injuries, snap counts, rosters (2012+) ...")
        try:
            inj, snaps, rost = load_injury_inputs(range(max(2012, args.train_start), last + 1))
            f = injury_features(games, inj, snaps, rost)
            print(f"  injury features on {int(f['inj_off_diff'].notna().sum()):,} games")
            df = df.join(f)
        except Exception as e:
            print(f"  (injury features skipped: {type(e).__name__}: {e})")
        print("referees (2015+) ...")
        try:
            df = df.join(referee_features(games))
        except Exception as e:
            print(f"  (referee features skipped: {type(e).__name__}: {e})")
    print("opening lines ...")
    has_open = False
    try:
        op = load_openers(args.openers)
        if op is not None:
            df = df.join(merge_openers(games, op))
            has_open = True
    except Exception as e:
        print(f"  (opening lines skipped: {type(e).__name__}: {e})")

    ref_cols = [c for g in REF_GROUPS for c in GROUPS[g]]
    old_adv = [c for g in OLD_ADV for c in GROUPS[g]]
    new = {k: avail(df, v) for k, v in NEW.items()}
    new = {k: v for k, v in new.items() if v}
    skipped = [k for k in NEW if k not in new]
    if skipped:
        print(f"  not available in this data (skipped): {skipped}")
    new_cols = [c for v in new.values() for c in v]
    everything = avail(df, ref_cols + old_adv) + new_cols

    base = df[df["played"] & (df["home_win"] != 0.5) & (df["season"] >= args.train_start)].copy()
    base["mkt_logit"] = logit(base["mkt_prob"])
    base["wk"] = base["season"].astype(str) + "-" + base["week"].astype(str)
    base["total_actual"] = base["home_score"] + base["away_score"]
    seasons = range(args.first_test, last + 1)

    def run(d, test, cols):
        return walk_forward_prob(d, cols, seasons, args.train_start).loc[test.index].to_numpy()

    rows = []
    # ---- A + B: new stats, without and on top of the closing line
    d = base.dropna(subset=avail(base, everything) + ["mkt_logit", "spread_line", "result"]).copy()
    have = sorted(d["season"].unique())
    print(f"\nseasons with every stat available: {have[0]}-{have[-1]}"
          + (f" (missing {[y for y in range(have[0], have[-1] + 1) if y not in have]})"
             if len(have) != have[-1] - have[0] + 1 else ""))
    first_test = max(args.first_test, have[min(2, len(have) - 1)])   # 2 seasons to learn from, 1 to stack
    seasons = range(first_test, last + 1)
    test = d[d["season"] >= first_test]
    print(f"sections A/B/E: {len(test):,} test games ({first_test}-{last})")
    ref_p = run(d, test, avail(d, ref_cols))
    for label, cols in new.items():
        rows.append(compare(test, ref_p, run(d, test, avail(d, ref_cols) + cols), f"+ {label}",
                            "best stats model", "A. no betting line"))
    rows.append(compare(test, ref_p, run(d, test, avail(d, ref_cols) + new_cols), "+ all new stats",
                        "best stats model", "A. no betting line"))
    mkt_p = run(d, test, ["mkt_logit"])
    for label, cols in new.items():
        rows.append(compare(test, mkt_p, run(d, test, ["mkt_logit"] + cols), f"Closing line + {label}",
                            "Closing line", "B. on top of the closing line"))
    # every stat combined into ONE out-of-sample model margin first (40+ separate inputs overfit)
    d["stats_margin"] = walk_forward_reg(d, everything, "result", range(have[1], last + 1), have[0])
    test = d.loc[test.index]
    every_p = run(d, test, ["mkt_logit", "stats_margin"])
    rows.append(compare(test, mkt_p, every_p, "Closing line + every stat (as one model)", "Closing line",
                        "B. on top of the closing line"))

    # ---- E: weak spots (closing line vs closing line + everything)
    seg_rows = []
    line_all = walk_forward_reg(d, ["spread_line", "stats_margin"], "result", seasons, args.train_start).loc[test.index]
    y = test["home_win"].to_numpy()

    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    dl = ll(every_p) - ll(mkt_p)
    for name, mask in segment_masks(test).items():
        m = mask.to_numpy()
        if m.sum() < 50:
            continue
        mean, lo, hi = paired_diff(dl[m], test["wk"].to_numpy()[m])
        r = ats_record(test[m], line_all.to_numpy()[m], test["spread_line"].to_numpy()[m],
                       test["result"].to_numpy()[m], thresholds=(1.0,))[0]
        seg_rows.append({"spot": name, "games": int(m.sum()),
                         "line_accuracy": round(100 * ((mkt_p[m] > 0.5) == (y[m] == 1)).mean(), 1),
                         "model_accuracy": round(100 * ((every_p[m] > 0.5) == (y[m] == 1)).mean(), 1),
                         "log_loss_change_pct": round(100 * mean / ll(mkt_p)[m].mean(), 2),
                         "ci_low": round(100 * lo / ll(mkt_p)[m].mean(), 2),
                         "ci_high": round(100 * hi / ll(mkt_p)[m].mean(), 2), "verdict": verdict(lo, hi),
                         "ats_bets_1pt": r["bets"], "ats_win_pct": r["win_pct"], "ats_ci": f"{r['ci_low']}-{r['ci_high']}"})
    seg = pd.DataFrame(seg_rows)

    # ---- D: opening line
    open_rows, move_rows, clv_rows = [], [], []
    if has_open and base["spread_open"].notna().sum() > 300:
        dd = base.dropna(subset=avail(base, everything) + ["spread_open", "mkt_prob_open", "spread_line", "result"]).copy()
        dd["open_logit"] = logit(dd["mkt_prob_open"].astype(float))
        hv = sorted(dd["season"].unique())
        dd["stats_margin"] = walk_forward_reg(dd, everything, "result", range(hv[1], last + 1), hv[0])
        open_first = max(first_test, hv[min(2, len(hv) - 1)])
        tt = dd[dd["season"] >= open_first]
        if len(tt) > 200:
            print(f"section D: {len(tt):,} test games with opening lines")
            open_p = run(dd, tt, ["open_logit"])
            close_p = run(dd, tt, ["mkt_logit"])
            open_rows.append(compare(tt, open_p, close_p, "Closing line", "Opening line", "D. opening line"))
            for label, cols in [("QB-Elo", GROUPS["QB-Elo (QB quality + QB changes)"]),
                                ("EPA, success, QB EPA", GROUPS["EPA per play + success rate"] + GROUPS["QB EPA per dropback"]),
                                ("injuries", new.get("Injuries: starters out (off/def)", []) + new.get("Injuries: questionable players", [])),
                                ("every stat (as one model)", ["stats_margin"])]:
                cols = avail(dd, cols)
                if cols:
                    open_rows.append(compare(tt, open_p, run(dd, tt, ["open_logit"] + cols), f"Opening line + {label}",
                                             "Opening line", "D. opening line"))
            # does the stats model predict where the line moves?
            stats_m = dd.loc[tt.index, "stats_margin"]
            edge = (stats_m - tt["spread_open"]).to_numpy()
            move = (tt["spread_line"] - tt["spread_open"]).to_numpy()
            r = np.corrcoef(edge, move)[0, 1]
            for thr in (0.0, 1.5, 3.0):
                m = (np.abs(edge) >= max(thr, 1e-9)) & (move != 0)
                toward = (np.sign(move[m]) == np.sign(edge[m])).mean() if m.any() else np.nan
                move_rows.append({"model_vs_open_at_least": thr, "games_line_moved": int(m.sum()),
                                  "moved_toward_model_pct": round(100 * toward, 1),
                                  "avg_move_toward_model_pts": round(float(np.mean(np.sign(edge[m]) * move[m])), 2) if m.any() else np.nan,
                                  "correlation": round(r, 3)})
            # bet the model's side at the opening number
            line_open = walk_forward_reg(dd, ["spread_open", "stats_margin"], "result", seasons, args.train_start).loc[tt.index]
            e2 = (line_open - tt["spread_open"]).to_numpy()
            for rec in ats_record(tt, line_open.to_numpy(), tt["spread_open"].to_numpy(), tt["result"].to_numpy()):
                thr = rec["min_disagreement"]
                m = np.abs(e2) >= max(thr, 1e-9)
                clv = np.sign(e2[m]) * move[m]
                clv_rows.append({"bet": "spread at opening number", **rec,
                                 "line_moved_our_way_pct": round(100 * (clv > 0).mean(), 1) if m.any() else np.nan,
                                 "moved_against_pct": round(100 * (clv < 0).mean(), 1) if m.any() else np.nan,
                                 "avg_clv_pts": round(float(clv.mean()), 2) if m.any() else np.nan})
            if tt["total_open"].notna().sum() > 200:
                tcols = avail(tt, TOTALS_NO_WX + TOTALS_PACE)   # betting days ahead: no game-day weather
                d3 = dd.dropna(subset=["total_open"] + tcols)
                t3 = d3[d3["season"] >= open_first]
                pt = walk_forward_reg(d3, ["total_open"] + tcols, "total_actual", seasons, args.train_start).loc[t3.index]
                tmove = (t3["total_line"] - t3["total_open"]).to_numpy()
                e3 = (pt - t3["total_open"]).to_numpy()
                for rec in ats_record(t3, pt.to_numpy(), t3["total_open"].to_numpy(), t3["total_actual"].to_numpy()):
                    m = np.abs(e3) >= max(rec["min_disagreement"], 1e-9)
                    clv = np.sign(e3[m]) * tmove[m]
                    clv_rows.append({"bet": "total at opening number", **rec,
                                     "line_moved_our_way_pct": round(100 * (clv > 0).mean(), 1) if m.any() else np.nan,
                                     "moved_against_pct": round(100 * (clv < 0).mean(), 1) if m.any() else np.nan,
                                     "avg_clv_pts": round(float(clv.mean()), 2) if m.any() else np.nan})
    elif has_open:
        print("  opening lines file has too few opening spreads; section D skipped")

    # ---- F: totals vs the closing total
    tot_rows = []
    tb, tp = avail(base, TOTALS_BASE), avail(base, TOTALS_PACE)
    tr = avail(base, ["ref_over"])
    d4 = base.dropna(subset=["total_line", "total_actual"] + tb + tp + tr)
    t4 = d4[d4["season"] >= first_test]
    if len(t4) > 200:
        nw = avail(base, TOTALS_NO_WX)
        sets = [("line only", []), ("line + ratings, weather", tb), ("+ pace, points per drive, pass rate", tb + tp),
                ("same, WITHOUT game-day weather", nw + tp)]
        if tr:
            sets.append(("+ referee tendency", tb + tp + tr))
        line_err = None
        for name, cols in sets:
            pr = walk_forward_reg(d4, ["total_line"] + cols, "total_actual", seasons, args.train_start).loc[t4.index]
            err = (pr - t4["total_actual"]).abs().to_numpy()
            if line_err is None:
                line_err = (t4["total_line"] - t4["total_actual"]).abs().to_numpy()
            mean, lo, hi = paired_diff(err - line_err, t4["wk"].to_numpy())
            rec = ats_record(t4, pr.to_numpy(), t4["total_line"].to_numpy(), t4["total_actual"].to_numpy(),
                             thresholds=(1.5,))[0]
            tot_rows.append({"model": name, "games": len(t4), "avg_miss_pts": round(err.mean(), 2),
                             "vs_posted_total_pts": round(mean, 3), "ci": f"{lo:+.3f} to {hi:+.3f}",
                             "verdict": verdict(lo, hi), "o/u bets (1.5+ pts off)": rec["bets"],
                             "win_pct": rec["win_pct"], "win_ci": f"{rec['ci_low']}-{rec['ci_high']}"})
    tot = pd.DataFrame(tot_rows)

    # ---- report
    res = pd.DataFrame(rows + open_rows)
    res.to_csv(out / "feature_lab2_winners.csv", index=False)
    seg.to_csv(out / "feature_lab2_spots.csv", index=False)
    pd.DataFrame(move_rows).to_csv(out / "feature_lab2_line_moves.csv", index=False)
    pd.DataFrame(clv_rows).to_csv(out / "feature_lab2_opening_bets.csv", index=False)
    tot.to_csv(out / "feature_lab2_totals.csv", index=False)
    show = ["experiment", "compared_to", "games", "accuracy", "accuracy_change_pts", "log_loss_change_pct",
            "ci_low_pct", "ci_high_pct", "verdict"]
    for sec in res["section"].unique():
        print(f"\n=== {sec} ===")
        print(res.loc[res["section"] == sec, show].to_string(index=False))
    print("\nlog_loss_change_pct < 0 = better probabilities. HELPS/HURTS only when the whole 95% interval agrees.")
    if move_rows:
        print("\n=== D. does the stats model predict which way the line moves (open -> close)? ===")
        print(pd.DataFrame(move_rows).to_string(index=False))
        print("50% = no better than a coin flip. Above ~55% with a positive average move = the model sees what the market learns later.")
        print("\n=== D. betting the model's side at the OPENING number (-110; break-even 52.4%) ===")
        print(pd.DataFrame(clv_rows).to_string(index=False))
    if len(seg):
        print("\n=== E. spots where Vegas might be weaker (closing line vs closing line + every stat as one model) ===")
        print(seg.to_string(index=False))
        print("7 spots tested at once: expect one to look good by luck now and then; trust only HELPS with a big sample.")
    if len(tot):
        print("\n=== F. totals vs the closing total (avg miss in points; negative = closer than the posted total) ===")
        print(tot.to_string(index=False))
    print(f"\nsaved output/feature_lab2_*.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
