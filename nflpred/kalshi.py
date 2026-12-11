"""Kalshi touchdown markets: free, two-way prices for "<player>: 1+ touchdowns".

In our test on 2026 games (scripts/kalshi_td.py: 2,925 player-games, 144 games) Kalshi's
pre-kickoff prices were the most accurate touchdown chances we have: log loss 0.4196 vs
0.4372 for our usage model, average price 19.0% vs 19.1% actual. So the app uses them as
its touchdown chances when available.

Public market-data API, no account or key: https://external-api.kalshi.com/trade-api/v2
Taker fee: 7% x price x (1 - price) per contract.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXNFLTD"
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS", "ARZ": "ARI", "HST": "HOU", "CLV": "CLE", "BLT": "BAL",
         "SD": "LAC", "OAK": "LV", "STL": "LA", "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO",
         "SFO": "SF", "TAM": "TB"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                                   "NOV", "DEC"], start=1)}
CACHE = config.DATA_DIR / "odds" / "kalshi"
_last_call = [0.0]


def get(path: str, params: dict | None = None, retries: int = 5):
    """GET a Kalshi public endpoint (JSON), rate-limited, with retries. None on 400/404."""
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(retries):
        wait = 0.08 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "nflpred/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            if e.code in (400, 404):
                return None
            raise
        except urllib.error.URLError:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Kalshi API not reachable: {url}")


def list_markets(status: str | None = "settled", historical: bool = False) -> list[dict]:
    path = "/historical/markets" if historical else "/markets"
    params = {"series_ticker": SERIES, "limit": 1000}
    if status and not historical:
        params["status"] = status
    out, cursor = [], None
    while True:
        r = get(path, dict(params, **({"cursor": cursor} if cursor else {})))
        if not r:
            break
        out += r.get("markets", [])
        cursor = r.get("cursor")
        if not cursor or not r.get("markets"):
            break
    return out


def one_plus(markets: list[dict]) -> list[dict]:
    """Keep the '1+ touchdowns' markets only."""
    m = [x for x in markets if str(x.get("ticker", "")).endswith("-1") and num(x.get("floor_strike")) == 0.5]
    return list({x["ticker"]: x for x in m}.values())


def parse_event(event_ticker: str):
    """KXNFLTD-26DEC07DALSEA -> (Timestamp 2026-12-07, 'DALSEA')"""
    m = re.match(rf"{SERIES}-(\d\d)([A-Z]{{3}})(\d\d)([A-Z]+)$", event_ticker or "")
    if not m or m.group(2) not in MON:
        return None, None
    return pd.Timestamp(year=2000 + int(m.group(1)), month=MON[m.group(2)], day=int(m.group(3))), m.group(4)


def games_by_date(games: pd.DataFrame) -> tuple[dict, set]:
    by = {}
    for _, row in games.iterrows():
        by.setdefault(pd.Timestamp(row["gameday"]).normalize(), []).append(row)
    return by, set(games["home_team"]) | set(games["away_team"])


def match_game(date, teams: str, by_date: dict, codes: set):
    """The nflverse game on (or a day either side of) `date` whose two teams spell `teams`."""
    if date is None or not teams:
        return None
    for split in range(2, len(teams) - 1):
        a, b = teams[:split], teams[split:]
        a, b = ALIAS.get(a, a), ALIAS.get(b, b)
        if a not in codes or b not in codes:
            continue
        for dd in (0, -1, 1):
            for g in by_date.get(date + pd.Timedelta(days=dd), []):
                if {g["home_team"], g["away_team"]} == {a, b}:
                    return g
    return None


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def fee(p):
    return 0.07 * p * (1 - p)


def player_name(market: dict) -> str:
    return str(market.get("title", "")).split(":")[0].strip()


def live_td(games: pd.DataFrame, max_spread: float = 0.10, save: bool = True) -> pd.DataFrame:
    """Current Kalshi prices for upcoming games' '1+ TD' markets.

    Columns: game_id, home, away, player, bid, ask, p_kalshi (mid), price_kalshi (decimal odds to
    buy Yes after the fee), volume, spread_ok. Saved to data/odds/kalshi_live_<stamp>.csv."""
    up = games[~games["played"]]
    by, codes = games_by_date(up)
    rows = []
    for m in one_plus(list_markets("open")):
        g = match_game(*parse_event(m.get("event_ticker")), by, codes)
        if g is None:
            continue
        bid, ask = num(m.get("yes_bid_dollars")), num(m.get("yes_ask_dollars"))
        ok = bid > 0 and ask < 1 and ask > bid and (ask - bid) <= max_spread
        rows.append({"game_id": g["game_id"], "home": g["home_team"], "away": g["away_team"],
                     "player": player_name(m), "bid": bid, "ask": ask,
                     "p_kalshi": (bid + ask) / 2 if ok else np.nan,
                     "price_kalshi": 1 / (ask + fee(ask)) if 0 < ask < 1 else np.nan,
                     "volume": num(m.get("volume_fp", m.get("volume"))), "spread_ok": ok,
                     "ticker": m.get("ticker")})
    df = pd.DataFrame(rows)
    if save and len(df):
        path = config.DATA_DIR / "odds" / f"kalshi_live_{datetime.now():%Y%m%d_%H%M}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def latest_live() -> tuple[pd.DataFrame, Path | None]:
    files = sorted((config.DATA_DIR / "odds").glob("kalshi_live_*.csv"))
    if not files:
        return pd.DataFrame(), None
    return pd.read_csv(files[-1]), files[-1]
