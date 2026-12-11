"""Anytime-touchdown (and other Yes/No player) props from The Odds API, priced by
cross-book consensus.

Credits (free plan = 500 / month):
  * GET /v4/sports/americanfootball_nfl/events                -> free, lists event ids
  * GET /v4/sports/americanfootball_nfl/events/{id}/odds       -> cost = markets returned x regions
    so one slate of anytime-TD props in region 'us' costs ~1 credit per game (~16 a week).

Fair price: TD props carry 8-15% hold and many books post only the "Yes" side, so there is
no clean two-way market to de-vig. For each player we estimate a fair probability at every
book (two-way books: de-vig; Yes-only books: implied / (1 + hold), hold measured from the
two-way books in the same snapshot or --hold), then take the median across the OTHER books
(leave-one-out) as the fair price for judging each book. Prices for the same player differ
more across books than in any other major NFL market, which is where the value is.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .odds import TEAM_ABBR, decimal_to_american, devig

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "nflpred/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.loads(r.read().decode())
        usage = {k: r.headers.get(k) for k in ("x-requests-remaining", "x-requests-used", "x-requests-last")}
    return body, usage


def fetch_events(api_key: str, days: int = 7) -> list:
    """Upcoming NFL events (free call)."""
    now = datetime.now(timezone.utc)
    q = urllib.parse.urlencode({"apiKey": api_key,
                                "commenceTimeFrom": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "commenceTimeTo": (now + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")})
    events, _ = _get(f"{BASE}/events?{q}")
    return events


def fetch_event_props(api_key: str, event_id: str, markets: str = "player_anytime_td",
                      regions: str = "us") -> tuple[dict, dict]:
    q = urllib.parse.urlencode({"apiKey": api_key, "regions": regions, "markets": markets,
                                "oddsFormat": "decimal"})
    return _get(f"{BASE}/events/{event_id}/odds?{q}")


def save_snapshot(event_odds: list) -> Path:
    d = config.DATA_DIR / "odds"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"props_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.json"
    p.write_text(json.dumps(event_odds))
    return p


def flatten_props(event_odds: list) -> pd.DataFrame:
    """One row per (event, book, market, player) with yes/no prices."""
    rows = []
    for ev in event_odds:
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    name = str(oc.get("name", "")).lower()
                    side = "yes" if name in ("yes", "over") else "no" if name in ("no", "under") else None
                    player = oc.get("description")
                    if side is None or not player:
                        continue
                    if name in ("over", "under") and oc.get("point") not in (None, 0.5):
                        continue  # only "at least one TD"
                    rows.append(dict(event_id=ev["id"], commence_time=ev.get("commence_time"),
                                     home_team=ev.get("home_team"), away_team=ev.get("away_team"),
                                     book=bk["key"], market=mk["key"], player=player, side=side,
                                     price=float(oc["price"])))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["commence_time"] = pd.to_datetime(df["commence_time"], utc=True)
    df["home"] = df["home_team"].map(TEAM_ABBR).fillna(df["home_team"])
    df["away"] = df["away_team"].map(TEAM_ABBR).fillna(df["away_team"])
    wide = (df.pivot_table(index=["event_id", "commence_time", "home", "away", "book", "market", "player"],
                           columns="side", values="price", aggfunc="max").reset_index())
    for c in ("yes", "no"):
        if c not in wide:
            wide[c] = np.nan
    return wide.rename(columns={"yes": "price_yes", "no": "price_no"})


def consensus_fair(wide: pd.DataFrame, hold: float | None = None, min_books: int = 3,
                   method: str = "power", sharp_books=("pinnacle", "circasports")) -> tuple[pd.DataFrame, float]:
    """Adds per-book fair estimate `p_book` and the fair probability `p_fair`: a sharp
    book's de-vigged two-way price when one is posted for that player, otherwise the
    leave-one-out median across the other books."""
    w = wide.copy()
    two = w["price_yes"].notna() & w["price_no"].notna()
    q_yes = 1 / w["price_yes"]
    w["p_book"] = np.nan
    if two.any():
        q = np.c_[q_yes[two], 1 / w.loc[two, "price_no"]]
        w.loc[two, "p_book"] = devig(q, method)[:, 0]
        overround = q.sum(axis=1) - 1
        measured = float(np.median(overround))
    else:
        measured = np.nan
    h = hold if hold is not None else (measured if two.sum() >= 10 else 0.12)
    one = w["price_yes"].notna() & ~two
    # Yes-only prices: books shade long shots much harder than favorites, so a flat
    # haircut makes every +3000 backup look like value. Use the power method's shape:
    # fair = q ** k, with k set so a typical 30% price loses exactly the hold.
    q0 = 0.30
    kpow = np.log(q0 / (1 + h)) / np.log(q0)
    w.loc[one, "p_book"] = q_yes[one] ** kpow

    def loo(g):
        vals = g["p_book"].to_numpy()
        out = np.full(len(vals), np.nan)
        for i in range(len(vals)):
            others = np.delete(vals, i)
            others = others[~np.isnan(others)]
            if len(others) >= min_books - 1 and len(vals) >= min_books:
                out[i] = np.median(others)
        return pd.Series(out, index=g.index)

    w["p_fair"] = w.groupby(["event_id", "market", "player"], group_keys=False)[["p_book"]].apply(loo)
    w["fair_source"] = "consensus"
    sharp = w[w["book"].isin(sharp_books) & two].groupby(["event_id", "market", "player"])["p_book"].mean()
    if len(sharp):
        key = pd.MultiIndex.from_frame(w[["event_id", "market", "player"]])
        sp = pd.Series(sharp.reindex(key).to_numpy(), index=w.index)
        w.loc[sp.notna(), "p_fair"] = sp[sp.notna()]
        w.loc[sp.notna(), "fair_source"] = "sharp"
    w["n_books"] = w.groupby(["event_id", "market", "player"])["book"].transform("count")
    return w, h


def _norm(name: str) -> str:
    s = re.sub(r"[.'\-]", "", str(name).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def evaluate_props(w: pd.DataFrame, model: pd.DataFrame | None = None, model_weight: float = 0.0) -> pd.DataFrame:
    """EV of the Yes (and No, where offered) side at each book."""
    d = w.copy()
    d["p_model"] = np.nan
    if model is not None and len(model):
        m = model.copy()
        m["key"] = m["player"].map(_norm)
        d["key"] = d["player"].map(_norm)
        d = d.merge(m[["key", "p_model", "model_team", "lambda"]].drop_duplicates("key"), on="key", how="left",
                    suffixes=("_x", ""))
        if "p_model_x" in d:
            d = d.drop(columns="p_model_x")
    d["p_used"] = d["p_fair"]
    if model_weight > 0:
        d["p_used"] = np.where(d["p_model"].notna() & d["p_fair"].notna(),
                               (1 - model_weight) * d["p_fair"] + model_weight * d["p_model"], d["p_fair"])
    out = []
    for side, price_col, p in (("Yes", "price_yes", d["p_used"]), ("No", "price_no", 1 - d["p_used"])):
        x = d[d[price_col].notna()].copy()
        x["side"] = side
        x["price"] = x[price_col]
        x["p_win"] = p[x.index]
        if side == "No":
            x["p_model"] = 1 - x["p_model"]
        b = x["price"] - 1
        x["ev"] = x["p_win"] * b - (1 - x["p_win"])
        x["kelly"] = ((b * x["p_win"] - (1 - x["p_win"])) / b).clip(lower=0)
        x["fair_price"] = 1 / x["p_win"]
        out.append(x)
    o = pd.concat(out, ignore_index=True)
    o = o[o["p_win"].notna()]
    o["american"] = decimal_to_american(o["price"]).round().astype(int)
    o["fair_american"] = decimal_to_american(o["fair_price"].clip(1.001, 1000)).round().astype(int)
    return o


def pick_props(c: pd.DataFrame, bankroll: float, min_ev: float = 0.05, kelly_fraction: float = 0.25,
               max_bet: float = 0.01, books: list[str] | None = None, max_ev: float = 0.40,
               max_price: float = 7.0, require_agree: bool = False) -> pd.DataFrame:
    x = c.copy()
    if books:
        x = x[x["book"].isin(books)]
    x = x[(x["ev"] >= min_ev) & (x["ev"] <= max_ev)]   # > 40% EV is almost always a stale/bad price
    x = x[x["price"] <= max_price]                        # long shots: consensus is least reliable
    if require_agree and x["p_model"].notna().any():
        # the model must also see value: its probability at least the market's fair probability
        x = x[x["p_model"].notna() & (x["p_model"] >= x["p_win"])]
    x = x.sort_values("ev", ascending=False).drop_duplicates(["event_id", "market", "player", "side"])
    x["stake"] = (np.minimum(kelly_fraction * x["kelly"], max_bet) * bankroll).round(2)
    return x[x["stake"] > 0].sort_values(["commence_time", "ev"], ascending=[True, False])
