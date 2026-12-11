"""Synthetic play-by-play opportunities, roster and an anytime-TD props snapshot built on
data/synthetic/games.csv, for offline testing of the TD model and td_props.py.

    python tests/make_td_test_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nflpred.odds import TEAM_ABBR  # noqa: E402
from nflpred.td_model import opportunities_from_pbp  # noqa: E402

ABBR_TEAM = {v: k for k, v in TEAM_ABBR.items()}
RUSH = {"RB1": 0.55, "RB2": 0.30, "QB": 0.15}
TGT = {"WR1": 0.28, "WR2": 0.20, "WR3": 0.14, "TE": 0.18, "RB1": 0.12, "RB2": 0.08}
YL_TD = [(1, 0.50), (2, 0.40), (5, 0.25), (10, 0.12), (20, 0.05), (40, 0.02), (100, 0.01)]


def td_prob(yl, kind):
    for edge, p in YL_TD:
        if yl <= edge:
            return p * (0.8 if kind == "target" else 1.0)
    return 0.01


def main():
    rng = np.random.default_rng(5)
    games = pd.read_csv(ROOT / "data/synthetic/games.csv")
    g = games[(games["season"] >= 2023)]
    rows = []
    talent = {}
    for _, gm in g[g["home_score"].notna()].iterrows():
        for team in (gm["home_team"], gm["away_team"]):
            for kind, usage, n in (("rush", RUSH, 26), ("target", TGT, 34)):
                names = list(usage)
                probs = np.array(list(usage.values()))
                for _ in range(n):
                    yl = int(np.clip(rng.gamma(2.2, 18), 1, 99))
                    who = rng.choice(names, p=probs / probs.sum())
                    pid = f"{team}-{who}"
                    t = talent.setdefault(pid, rng.normal(1, 0.15))
                    td = rng.random() < td_prob(yl, kind) * t
                    rows.append(dict(game_id=gm["game_id"], season=gm["season"], week=gm["week"],
                                     season_type="REG", posteam=team, yardline_100=yl,
                                     rusher_player_id=pid if kind == "rush" else None,
                                     receiver_player_id=pid if kind == "target" else None,
                                     td_player_id=pid if td else None, td_team=team if td else None,
                                     touchdown=int(td), two_point_attempt=0))
    pbp = pd.DataFrame(rows)
    opps = opportunities_from_pbp(pbp)
    out = ROOT / "data/synthetic"
    opps.to_csv(out / "td_opps.csv", index=False)

    teams = sorted(set(games.loc[games["season"] == 2026, "home_team"]))
    roster = pd.DataFrame([dict(player_id=f"{t}-{pos}", full_name=f"{t} {pos} Jr.", team=t,
                                position=pos[:2] if pos != "TE" else "TE")
                           for t in teams for pos in ("QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE")])
    roster.to_csv(out / "roster.csv", index=False)

    # props snapshot for the next synthetic week
    up = games[games["home_score"].isna()].sort_values("gameday")
    wk = up[up["week"] == up["week"].min()]
    events = []
    for _, gm in wk.iterrows():
        books = []
        for key, hold, two_way in (("draftkings", 0.13, False), ("fanduel", 0.12, False),
                                   ("betmgm", 0.14, False), ("caesars", 0.13, False), ("pinnacle", 0.06, True)):
            outcomes = []
            for team in (gm["home_team"], gm["away_team"]):
                for pos, base in (("RB1", 0.42), ("RB2", 0.22), ("WR1", 0.38), ("WR2", 0.26),
                                  ("WR3", 0.17), ("TE", 0.24), ("QB", 0.12)):
                    p = float(np.clip(base * rng.normal(1, 0.08), 0.03, 0.8))
                    price = round(1 / (p * (1 + hold)), 2)
                    outcomes.append({"name": "Yes", "description": f"{team} {pos}", "price": price})
                    if two_way:
                        outcomes.append({"name": "No", "description": f"{team} {pos}",
                                         "price": round(1 / ((1 - p) * (1 + hold)), 2)})
            books.append({"key": key, "title": key, "markets": [{"key": "player_anytime_td", "outcomes": outcomes}]})
        events.append({"id": f"p{gm['game_id']}", "commence_time": f"{gm['gameday']}T18:00:00Z",
                       "home_team": ABBR_TEAM.get(gm["home_team"], gm["home_team"]),
                       "away_team": ABBR_TEAM.get(gm["away_team"], gm["away_team"]), "bookmakers": books})
    (ROOT / "data/odds").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/odds/test_props.json").write_text(json.dumps(events))
    print(f"opps rows {len(opps)}, roster {len(roster)}, props events {len(events)}")


if __name__ == "__main__":
    main()
