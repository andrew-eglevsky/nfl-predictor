#!/usr/bin/env python3
"""Community strategies lab: the NFL betting ideas that keep coming up on r/sportsbook,
r/algobetting and in betting media, backtested on real closing lines (nflverse games.csv).

    python3 scripts/reddit_lab.py                     # 2006 to now; downloads nothing new
    python3 scripts/reddit_lab.py --teaser-price -130

Strategies:
  Teasers   Wong teasers (6-pt, 2-team: favorites -7.5 to -8.5 down to -1.5/-2.5, underdogs
            +1.5 to +2.5 up to +7.5/+8.5), classic and the updated rules (road teams, total <= 49)
  Totals    unders overall, prime-time unders, division unders, high-total unders (50+),
            "under momentum" (Shank & Nofsinger: bet unders after a week where 60%+ of games
            went under; their data ran 2003-2017, so 2018+ here is a true out-of-sample test)
  Spreads   home underdogs, divisional underdogs, underdogs of 7+, road favorites,
            overreaction (back a team after it missed the spread by 14+, fade after it beat it by 14+),
            luck regression (fade teams whose record beats their point differential, back the reverse)

Every bet is graded at the actual closing price when nflverse has it (else -110).
Verdict: EDGE only if the full-period 95% interval on ROI is above zero AND it made money in
both halves of the sample. "lead" = positive in both halves but not proven. Many strategies are
tested at once, so expect one or two to look good by luck.
Output: output/reddit_lab.csv, output/reddit_lab_teasers.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config  # noqa: E402
from nflpred.data import load_games  # noqa: E402


def payout(odds) -> np.ndarray:
    """Profit per 1 unit staked on a win, from American odds (missing -> -110)."""
    o = pd.to_numeric(pd.Series(odds), errors="coerce").fillna(-110.0).to_numpy()
    return np.where(o < 0, 100.0 / -o, o / 100.0)


def summarize(name, group, df, mid, recent):
    """df: rows with season, won (1 win / 0 loss / NaN push), pay (profit per unit if won)."""
    if df.empty:
        return {"group": group, "strategy": name, "bets": 0}
    prof = np.where(df["won"] == 1, df["pay"], np.where(df["won"] == 0, -1.0, 0.0))
    n = len(prof)
    roi = prof.mean()
    se = prof.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    dec = df["won"].dropna()
    s = df["season"].to_numpy()
    half = lambda m: prof[m].mean() if m.any() else np.nan  # noqa: E731
    r1, r2, r3 = half(s < mid), half(s >= mid), half(s >= recent)
    lo, hi = roi - 1.96 * se, roi + 1.96 * se
    if lo > 0 and r1 > 0 and r2 > 0:
        v = "EDGE"
    elif r1 > 0 and r2 > 0:
        v = "lead"
    else:
        v = "no"
    return {"group": group, "strategy": name, "bets": n, "win_pct": round(100 * dec.mean(), 1),
            "roi_pct": round(100 * roi, 1), "ci": f"{100 * lo:+.1f} to {100 * hi:+.1f}",
            f"roi_before_{mid}": round(100 * r1, 1), f"roi_{mid}_on": round(100 * r2, 1),
            f"roi_{recent}_on": round(100 * r3, 1), "verdict": v}


def sides(g: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, from that team's point of view (spread bets)."""
    rows = []
    for side, sign, odds_col in (("home", 1, "home_spread_odds"), ("away", -1, "away_spread_odds")):
        d = pd.DataFrame({
            "game_id": g["game_id"], "season": g["season"], "week": g["week"], "kickoff": g["kickoff"],
            "side": side, "team": g[f"{side}_fr"], "opp": g["away_fr" if side == "home" else "home_fr"],
            "line": -sign * g["spread_line"],            # the team's spread: negative = favored
            "margin": sign * g["result"],                # team points minus opponent points
            "div_game": g["div_game"], "total_line": g["total_line"],
            "pay": payout(g[odds_col]) if odds_col in g else payout(np.full(len(g), np.nan)),
            "pf": g["home_score"] if side == "home" else g["away_score"],
            "pa": g["away_score"] if side == "home" else g["home_score"],
        })
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    ats = s["margin"] + s["line"]
    s["ats_margin"] = ats
    s["won"] = np.where(ats > 0, 1.0, np.where(ats < 0, 0.0, np.nan))
    return s


def add_team_history(s: pd.DataFrame) -> pd.DataFrame:
    """Previous game's ATS margin and season-to-date luck (record minus point-differential record)."""
    s = s.sort_values(["team", "kickoff"]).copy()
    g = s.groupby(["team", "season"], sort=False)
    s["prev_ats"] = g["ats_margin"].shift(1)
    win = np.where(s["margin"] > 0, 1.0, np.where(s["margin"] < 0, 0.0, 0.5))
    s["_w"] = win
    s["games_before"] = g.cumcount()
    s["wins_before"] = g["_w"].cumsum() - s["_w"]
    s["pf_before"] = g["pf"].cumsum() - s["pf"]
    s["pa_before"] = g["pa"].cumsum() - s["pa"]
    k = 2.37
    pyth = s["pf_before"] ** k / (s["pf_before"] ** k + s["pa_before"] ** k)
    s["luck"] = np.where(s["games_before"] >= 4, s["wins_before"] / s["games_before"].clip(lower=1) - pyth, np.nan)
    return s.drop(columns="_w")


def opposite(s: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Rows for the OTHER team in the games where `mask` is true (to 'fade' a team)."""
    keys = s.loc[mask, ["game_id", "side"]].copy()
    keys["side"] = np.where(keys["side"] == "home", "away", "home")
    return s.merge(keys, on=["game_id", "side"], how="inner")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games")
    ap.add_argument("--start", type=int, default=2006)
    ap.add_argument("--mid", type=int, default=2016, help="split year for the two halves")
    ap.add_argument("--recent", type=int, default=2021)
    ap.add_argument("--teaser-price", type=int, default=-120, help="2-team 6-pt teaser price (books: -120 to -140)")
    ap.add_argument("--out", default=str(config.OUTPUT_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 20)

    games = load_games(args.games)
    g = games[games["played"] & (games["season"] >= args.start)].dropna(subset=["spread_line", "total_line"]).copy()
    print(f"{len(g):,} games with closing lines, {g['season'].min()}-{g['season'].max()}")
    S = add_team_history(sides(g))
    rows = []
    sm = lambda name, grp, d: rows.append(summarize(name, grp, d, args.mid, args.recent))  # noqa: E731

    # ---- totals
    under_won = np.where(g["total"] < g["total_line"], 1.0, np.where(g["total"] > g["total_line"], 0.0, np.nan))
    T = pd.DataFrame({"season": g["season"], "week": g["week"], "won": under_won,
                      "pay": payout(g["under_odds"]) if "under_odds" in g else payout(np.full(len(g), np.nan))},
                     index=g.index)
    hour = g["kickoff"].dt.hour
    sm("Every under", "Totals", T)
    sm("Prime-time unders (7pm ET or later)", "Totals", T[hour >= 19])
    sm("Division-game unders", "Totals", T[g["div_game"] == 1])
    sm("High-total unders (50+)", "Totals", T[g["total_line"] >= 50])
    # under momentum: share of the previous k weeks' games that went under (same season)
    wk = T.groupby(["season", "week"])["won"].agg(["sum", "count"]).reset_index().sort_values(["season", "week"])
    for k in (1, 2, 3):
        roll_s = wk.groupby("season")["sum"].transform(lambda x: x.shift(1).rolling(k).sum())
        roll_n = wk.groupby("season")["count"].transform(lambda x: x.shift(1).rolling(k).sum())
        wk[f"prev{k}"] = roll_s / roll_n
    Tm = T.merge(wk[["season", "week", "prev1", "prev2", "prev3"]], on=["season", "week"], how="left")
    for k in (1, 2, 3):
        sm(f"Under momentum: 60%+ unders in last {k} wk", "Totals", Tm[Tm[f"prev{k}"] >= 0.60])
    for k in (1,):
        oos = Tm[(Tm[f"prev{k}"] >= 0.60) & (Tm["season"] >= 2018)]
        sm(f"  same, 2018+ only (after the study's data)", "Totals", oos)

    # ---- spreads
    dog, fav = S["line"] > 0, S["line"] < 0
    sm("Home underdogs", "Spreads", S[dog & (S["side"] == "home")])
    sm("Divisional underdogs", "Spreads", S[dog & (S["div_game"] == 1)])
    sm("Underdogs of 7+", "Spreads", S[S["line"] >= 7])
    sm("Road favorites", "Spreads", S[fav & (S["side"] == "away")])
    sm("Back team that missed the spread by 14+ last game", "Spreads", S[S["prev_ats"] <= -14])
    sm("Fade team that beat the spread by 14+ last game", "Spreads", opposite(S, S["prev_ats"] >= 14))
    sm("Fade 'lucky' teams (record > point diff by .15+)", "Spreads", opposite(S, S["luck"] >= 0.15))
    sm("Back 'unlucky' teams (record < point diff by .15+)", "Spreads", S[S["luck"] <= -0.15])
    res = pd.DataFrame(rows)

    # ---- Wong teasers (leg level)
    tease = S.copy()
    tease["teased"] = tease["line"] + 6
    leg = tease["margin"] + tease["teased"]
    tease["leg_won"] = np.where(leg > 0, 1.0, np.where(leg < 0, 0.0, np.nan))
    wong = tease["line"].isin([-7.5, -8.0, -8.5, 1.5, 2.0, 2.5])
    p_price = 100.0 / abs(args.teaser_price) if args.teaser_price < 0 else args.teaser_price / 100.0
    need = np.sqrt(1 / (1 + p_price))
    trows = []
    variants = {"Wong classic (all)": wong,
                "  favorites -7.5 to -8.5": wong & (tease["line"] < 0),
                "  underdogs +1.5 to +2.5": wong & (tease["line"] > 0),
                "Wong updated: road teams, total <= 49": wong & (tease["side"] == "away") & (tease["total_line"] <= 49)}
    periods = {f"{args.start}-{args.mid - 1}": tease["season"] < args.mid,
               f"{args.mid}-{args.recent - 1}": tease["season"].between(args.mid, args.recent - 1),
               f"{args.recent}+": tease["season"] >= args.recent,
               "all": tease["season"] >= 0}
    for vname, vm in variants.items():
        for pname, pm in periods.items():
            d = tease.loc[vm & pm, "leg_won"].dropna()
            if len(d) == 0:
                continue
            p = d.mean()
            se = np.sqrt(p * (1 - p) / len(d))
            trows.append({"teaser": vname, "period": pname, "legs": len(d), "leg_win_pct": round(100 * p, 1),
                          "ci": f"{100 * (p - 1.96 * se):.1f}-{100 * (p + 1.96 * se):.1f}",
                          "needed_pct": round(100 * need, 1),
                          "two_team_roi_pct": round(100 * (p * p * (1 + p_price) - 1), 1)})
    tz = pd.DataFrame(trows)

    res.to_csv(out / "reddit_lab.csv", index=False)
    tz.to_csv(out / "reddit_lab_teasers.csv", index=False)
    for grp in res["group"].unique():
        print(f"\n=== {grp} ===")
        print(res[res["group"] == grp].drop(columns="group").to_string(index=False))
    print(f"\n=== Wong teasers (6-pt, 2-team at {args.teaser_price}; legs must win {100 * need:.1f}% to break even) ===")
    print(tz.to_string(index=False))
    print("\nEDGE = 95% interval above zero and profitable in both halves. lead = profitable in both halves, not proven.")
    print(f"{len(res)} strategies tested at once: one or two can look good by luck alone.")
    print(f"saved {out / 'reddit_lab.csv'} and {out / 'reddit_lab_teasers.csv'}")


if __name__ == "__main__":
    main()
