"""Live odds from The Odds API (https://the-odds-api.com), odds conversions and de-vigging.

Endpoint (v4): GET https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds
    ?apiKey=KEY&regions=us,us2,eu&markets=h2h,spreads,totals&oddsFormat=decimal
Cost: 1 credit per market per region per call (3 markets x 3 regions = 9 credits).
Response: [{id, commence_time, home_team, away_team, bookmakers:[{key, title, markets:[
           {key, last_update, outcomes:[{name, price, point}]}]}]}]
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"

TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

# Books whose prices are treated as the "true" market when present (sharpest first).
DEFAULT_SHARP_BOOKS = ["pinnacle", "circasports", "lowvig", "betonlineag"]


# --------------------------------------------------------------------------- conversions

def american_to_decimal(a):
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100.0, 1 + 100.0 / np.abs(a))


def decimal_to_american(d):
    d = np.asarray(d, float)
    return np.where(d >= 2, (d - 1) * 100.0, -100.0 / (d - 1))


def devig(implied: np.ndarray, method: str = "power") -> np.ndarray:
    """Remove the bookmaker margin from implied probabilities (rows = markets,
    columns = outcomes). 'multiplicative' divides by the overround; 'power' finds k with
    sum(p_i ** k) = 1, which shades longshots more (handles favorite-longshot bias)."""
    q = np.atleast_2d(np.asarray(implied, float))
    if method == "multiplicative":
        return q / q.sum(axis=1, keepdims=True)
    lo, hi = np.full(len(q), 0.5), np.full(len(q), 3.0)
    for _ in range(60):
        k = (lo + hi) / 2
        s = (q ** k[:, None]).sum(axis=1)
        lo = np.where(s > 1, k, lo)
        hi = np.where(s <= 1, k, hi)
    p = q ** ((lo + hi) / 2)[:, None]
    return p / p.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- fetching

def fetch_odds(api_key: str, regions: str = "us,us2,eu", markets: str = "h2h,spreads,totals",
               save: bool = True) -> tuple[list, dict]:
    params = urllib.parse.urlencode({"apiKey": api_key, "regions": regions, "markets": markets,
                                     "oddsFormat": "decimal"})
    req = urllib.request.Request(f"{ODDS_URL}?{params}", headers={"User-Agent": "nflpred/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        events = json.loads(r.read().decode())
        usage = {k: r.headers.get(k) for k in ("x-requests-remaining", "x-requests-used", "x-requests-last")}
    if save:
        d = config.DATA_DIR / "odds"
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
        (d / f"odds_{stamp}.json").write_text(json.dumps(events))
    return events, usage


def load_snapshot(path: str | Path) -> list:
    return json.loads(Path(path).read_text())


def flatten(events: list) -> pd.DataFrame:
    """One row per (event, book, market, outcome) with home/away/over/under sides."""
    rows = []
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    name = oc["name"]
                    side = ("home" if name == home else "away" if name == away
                            else name.lower())  # over / under
                    rows.append(dict(
                        event_id=ev["id"], commence_time=ev["commence_time"],
                        home_team=home, away_team=away,
                        home=TEAM_ABBR.get(home, home), away=TEAM_ABBR.get(away, away),
                        book=bk["key"], book_title=bk.get("title", bk["key"]),
                        market=mk["key"], side=side, point=oc.get("point"),
                        price=float(oc["price"]),
                        last_update=mk.get("last_update", bk.get("last_update")),
                    ))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["commence_time"] = pd.to_datetime(df["commence_time"], utc=True)
    df["last_update"] = pd.to_datetime(df["last_update"], utc=True, errors="coerce")
    return df


def two_way(df: pd.DataFrame) -> pd.DataFrame:
    """Pair the two sides of each (event, book, market) into one row:
    h2h -> home/away prices; spreads -> home line (nflverse sign: + = home favored);
    totals -> line with over/under prices."""
    out = []
    for (eid, book, market), g in df.groupby(["event_id", "book", "market"]):
        s = g.set_index("side")
        base = g.iloc[0][["event_id", "commence_time", "home", "away", "home_team", "away_team",
                          "book", "book_title", "market", "last_update"]].to_dict()
        if market in ("h2h", "spreads") and {"home", "away"} <= set(s.index):
            row = dict(base, price_a=s.at["home", "price"], price_b=s.at["away", "price"],
                       side_a="home", side_b="away")
            if market == "spreads":
                ph, pa = s.at["home", "point"], s.at["away", "point"]
                if pd.isna(ph) or pd.isna(pa) or abs(ph + pa) > 1e-9:
                    continue  # mismatched lines (shouldn't happen)
                row["line"] = -float(ph)      # home -3.5 -> line +3.5 (home favored)
            out.append(row)
        elif market == "totals" and {"over", "under"} <= set(s.index):
            if s.at["over", "point"] != s.at["under", "point"]:
                continue
            out.append(dict(base, price_a=s.at["over", "price"], price_b=s.at["under", "price"],
                            side_a="over", side_b="under", line=float(s.at["over", "point"])))
    return pd.DataFrame(out)
