"""Build a fake Odds API v4 response (same JSON shape) for offline testing of the EV finder.
A 'pinnacle' book prices each game near fair with low vig; several soft books add more
vig plus random line/price noise, so a few soft prices end up +EV.

    python tests/make_odds_snapshot.py --out data/odds/test_snapshot.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

TEAMS = ["Kansas City Chiefs", "Buffalo Bills", "Philadelphia Eagles", "Dallas Cowboys",
         "Detroit Lions", "Green Bay Packers", "San Francisco 49ers", "Seattle Seahawks",
         "Baltimore Ravens", "Pittsburgh Steelers", "Miami Dolphins", "New York Jets"]


def dec(p, vig):
    return round(1 / (p * (1 + vig)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/odds/test_snapshot.json")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    from scipy.stats import norm
    events = []
    for i in range(0, len(TEAMS), 2):
        home, away = TEAMS[i], TEAMS[i + 1]
        mu = rng.normal(2, 5)                    # true expected home margin
        tot = rng.normal(45, 4)
        books = []
        for key, vig, noise in (("pinnacle", 0.025, 0.0), ("draftkings", 0.048, 0.03),
                                ("fanduel", 0.045, 0.03), ("betmgm", 0.05, 0.04), ("caesars", 0.05, 0.04)):
            line = round(mu * 2) / 2 + (rng.choice([-0.5, 0, 0.5]) if noise else 0)
            p_cov = norm.cdf((mu - line) / 13.5) + rng.normal(0, noise)
            p_ml = norm.cdf(mu / 13.5) + rng.normal(0, noise)
            tl = round(tot * 2) / 2 + (rng.choice([-0.5, 0, 0.5]) if noise else 0)
            p_ov = norm.cdf((tot - tl) / 13.0) + rng.normal(0, noise)
            books.append({"key": key, "title": key.title(), "markets": [
                {"key": "h2h", "last_update": "2026-12-10T17:00:00Z", "outcomes": [
                    {"name": home, "price": dec(p_ml, vig)}, {"name": away, "price": dec(1 - p_ml, vig)}]},
                {"key": "spreads", "last_update": "2026-12-10T17:00:00Z", "outcomes": [
                    {"name": home, "price": dec(p_cov, vig), "point": -line},
                    {"name": away, "price": dec(1 - p_cov, vig), "point": line}]},
                {"key": "totals", "last_update": "2026-12-10T17:00:00Z", "outcomes": [
                    {"name": "Over", "price": dec(p_ov, vig), "point": tl},
                    {"name": "Under", "price": dec(1 - p_ov, vig), "point": tl}]},
            ]})
        events.append({"id": f"evt{i}", "sport_key": "americanfootball_nfl",
                       "commence_time": "2026-12-13T18:00:00Z", "home_team": home,
                       "away_team": away, "bookmakers": books})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(events))
    print(f"wrote {len(events)} events -> {a.out}")


if __name__ == "__main__":
    main()
