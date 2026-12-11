"""Leakage test: scrambling every result AFTER a cutoff must not change any feature of any
game that kicks off at or before the cutoff (including the cutoff game itself).

    python tests/test_leakage.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from make_synthetic import simulate  # noqa: E402
from nflpred.data import clean_games  # noqa: E402
from nflpred.features import build_features  # noqa: E402

RESULT_COLS = {"home_score", "away_score", "result", "total", "home_win", "overtime"}


def main():
    raw, tg = simulate(seasons=range(1999, 2012), seed=3)
    games = clean_games(raw)
    rng = np.random.default_rng(0)
    adv = ["early_epa", "neutral_epa", "explosive", "turnover", "cpoe", "proe", "ppd", "st_epa", "sack_rate",
           "penalty_yds", "go_rate", "drives"]
    for side in ("off", "def"):   # stand-ins for the advanced play-by-play stats
        for c in adv:
            tg[f"{side}_{c}"] = tg[f"{side}_epa"] + rng.normal(0, 0.1, len(tg))
    cut = games.loc[(games["season"] == 2008) & (games["week"] == 9), "kickoff"].min()
    print("cutoff:", cut)

    f1 = build_features(games, tg)

    g2 = games.copy()
    after = g2["kickoff"] > cut
    after_cut_game = g2["kickoff"] >= cut  # the cutoff game's own result is also scrambled
    n = int(after_cut_game.sum())
    g2.loc[after_cut_game, "home_score"] = rng.integers(0, 50, n).astype(float)
    g2.loc[after_cut_game, "away_score"] = rng.integers(0, 50, n).astype(float)
    g2["result"] = g2["home_score"] - g2["away_score"]
    g2["total"] = g2["home_score"] + g2["away_score"]
    tg2 = tg.copy()
    ids = set(g2.loc[after_cut_game, "game_id"])
    m = tg2["game_id"].isin(ids)
    for c in ["off_epa", "off_pass_epa", "off_rush_epa", "off_sr", "qb_epa_db"] + [f"off_{a}" for a in adv]:
        tg2.loc[m, c] = rng.normal(0, 1, int(m.sum()))
    f2 = build_features(g2, tg2)

    before = games["kickoff"] <= cut
    feat_cols = [c for c in f1.columns if c not in RESULT_COLS and pd.api.types.is_numeric_dtype(f1[c])]
    bad = []
    for c in feat_cols:
        a, b = f1.loc[before, c].to_numpy(float), f2.loc[before, c].to_numpy(float)
        if not np.allclose(a, b, equal_nan=True):
            bad.append(c)
    # sanity: features after the cutoff SHOULD differ (otherwise the test is vacuous)
    changed_after = [c for c in ["elo_diff", "sr_margin", "epa_net_diff", "qb_epa_diff", "ppd_net_diff",
                                 "cpoe_net_diff", "st_epa_net_diff", "drives_sum"]
                     if not np.allclose(f1.loc[after, c].to_numpy(float), f2.loc[after, c].to_numpy(float), equal_nan=True)]
    print(f"checked {len(feat_cols)} feature columns on {int(before.sum())} games at/before cutoff")
    print("features that changed after the cutoff (expected):", changed_after)
    if bad:
        print("LEAKAGE in:", bad)
        sys.exit(1)
    assert len(changed_after) == 8, "test is vacuous"
    print("PASS: no future information leaks into pre-game features")


if __name__ == "__main__":
    main()
