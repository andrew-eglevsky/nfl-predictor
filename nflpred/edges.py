"""Where the money is: prices above the fair price, promo conversion and Wong teasers.

Fair price = the sharpest chance available: for moneylines the no-vig price of the sharpest book
posting the game (Pinnacle first; else the no-vig median of all books), for touchdowns Kalshi's
mid price when its market is tight. A bet is worth making when your sportsbook pays more than
that fair chance implies, or when a promo (profit boost, bonus bet) closes the gap.

Research behind each piece: scripts/parlay_lab.py (boosts, teasers) and the project summary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .odds import flatten
from .suggest import TEAM_NAME, _norm, market_view, td_book_prices

# Wong teasers: underdogs of +1.5 to +2.5 teased 6 points hit 77.1% from 2010 to 2026 (78.8% when
# the game total was under 49); two-team teasers at -120 returned +10.5% (scripts/parlay_lab.py).
WONG_LO, WONG_HI, WONG_TOTAL = 1.5, 2.5, 49.0
WONG_RATE, WONG_RATE_LOW_TOTAL = 0.771, 0.788
TEASER_BOOK, TEASER_PRICE = "draftkings", 1 + 100 / 120


def boosted_price(price, boost: float):
    """Decimal price after a profit boost (the boost multiplies the winnings, not the stake)."""
    return 1 + (np.asarray(price, float) - 1) * (1 + boost)


def boost_needed(p_all: float, price: float) -> float:
    """Profit boost that makes a bet break even at chance p_all (0 or less: already worth it)."""
    if not (p_all > 0 and price > 1):
        return np.nan
    return (1 / p_all - 1) / (price - 1) - 1


# --------------------------------------------------------------------------- fair chances

def fair_ml(lines: list) -> pd.DataFrame:
    """Fair win chance for both teams of every game: home, away, side, p_fair, fair_source."""
    m = market_view(lines)
    if m.empty:
        return pd.DataFrame(columns=["home", "away", "side", "p_fair", "fair_source"])
    m = m.dropna(subset=["p_home_mkt"])
    h = m.assign(side="home", p_fair=m["p_home_mkt"])
    a = m.assign(side="away", p_fair=1 - m["p_home_mkt"])
    return pd.concat([h, a])[["home", "away", "side", "p_fair", "mkt_source"]].rename(columns={"mkt_source": "fair_source"})


def _upcoming(f: pd.DataFrame, now_utc: pd.Timestamp | None) -> pd.DataFrame:
    now_utc = now_utc or pd.Timestamp.now(tz="UTC")
    return f[f["commence_time"] > now_utc] if "commence_time" in f and len(f) else f


def ml_value(lines: list, books: list[str], min_ev: float = 0.0, now_utc=None) -> pd.DataFrame:
    """Every moneyline at your sportsbooks with its fair chance and expected value (per 1 unit),
    best book per team first. Games already started are left out."""
    cols = ["game", "home", "away", "side", "team", "label", "book", "price", "p_fair", "fair_source", "ev"]
    f = flatten(lines)
    if f.empty:
        return pd.DataFrame(columns=cols)
    f = _upcoming(f[f["market"] == "h2h"], now_utc)
    f = f[f["book"].isin(books)] if books else f
    v = f[["home", "away", "side", "book", "price"]].merge(fair_ml(lines), on=["home", "away", "side"], how="inner")
    v["team"] = np.where(v["side"] == "home", v["home"], v["away"])
    v["game"] = v["away"] + "@" + v["home"]
    v["label"] = v["team"].map(lambda t: f"{TEAM_NAME.get(t, t)} to win")
    v["ev"] = v["p_fair"] * v["price"] - 1
    v = v.sort_values("ev", ascending=False)
    return v[v["ev"] >= min_ev][cols].reset_index(drop=True)


def td_value(props: list, kalshi: pd.DataFrame, books: list[str], min_ev: float = 0.0) -> pd.DataFrame:
    """Every anytime-touchdown price at your sportsbooks for players Kalshi prices tightly, with
    Kalshi's chance (p_fair) and expected value per 1 unit, best first."""
    cols = ["game", "home", "away", "player", "label", "book", "price", "p_fair", "fair_source", "ev"]
    bp = td_book_prices(props, books) if props else pd.DataFrame()
    if bp.empty or kalshi is None or not len(kalshi) or "p_kalshi" not in kalshi:
        return pd.DataFrame(columns=cols)
    k = kalshi.dropna(subset=["p_kalshi"]).assign(nk=lambda x: x["player"].map(_norm))
    k = k.sort_values("volume", ascending=False).drop_duplicates(["home", "away", "nk"])
    v = bp.assign(nk=bp["player"].map(_norm)).merge(k[["home", "away", "nk", "p_kalshi"]], on=["home", "away", "nk"])
    v = v.rename(columns={"p_kalshi": "p_fair"}).assign(fair_source="kalshi")
    v["game"] = v["away"] + "@" + v["home"]
    v["label"] = v["player"] + " to score"
    v["ev"] = v["p_fair"] * v["price"] - 1
    v = v.sort_values("ev", ascending=False)
    return v[v["ev"] >= min_ev][cols].reset_index(drop=True)


def american_to_decimal(text: str) -> float:
    """'+110' -> 2.10, '-120' -> 1.833; NaN when it isn't American odds."""
    try:
        o = float(str(text).replace("−", "-").replace("+", "").strip())
    except ValueError:
        return np.nan
    if -100 < o < 100:
        return np.nan
    return 1 + (o / 100 if o > 0 else 100 / -o)


def check_boost(fair: list[float], boosted_price: float) -> dict:
    """A boosted bet (one leg or a parlay of legs from different games): fair chance that it hits,
    the fair price, and the expected return per unit at the boosted price."""
    p = float(np.prod(fair)) if len(fair) else np.nan
    return {"p": p, "fair_price": 1 / p if p > 0 else np.nan, "ev": p * boosted_price - 1}


# --------------------------------------------------------------------------- promo conversion

def promo_conversions(lines: list, books: list[str], promo_book: str, amount: float, kind: str = "bonus",
                      boost: float = 0.0, now_utc=None, n: int = 3) -> pd.DataFrame:
    """Best ways to turn a promo into money you keep whatever happens, using moneylines.

    kind "bonus": a bonus bet (free bet) of `amount` at promo_book. It pays only the winnings, so it
      goes on the side with the bigger payout; cash on the other side at any of your books (hedge)
      makes both results pay the same.
    kind "boost": a profit boost on a cash bet of `amount` at promo_book; same hedge idea.
    Returns rows: bet (team, book, price, stake), hedge (team, book, price, stake), locked (units you
    keep either way) and rate (locked / amount)."""
    f = flatten(lines)
    cols = ["game", "bet_team", "bet_book", "bet_price", "bet_stake", "hedge_team", "hedge_book", "hedge_price",
            "hedge_stake", "locked", "rate"]
    if f.empty or amount <= 0:
        return pd.DataFrame(columns=cols)
    f = _upcoming(f[f["market"] == "h2h"], now_utc)
    f = f[f["book"].isin(set(books) | {promo_book})] if books else f
    out = []
    for (home, away), g in f.groupby(["home", "away"]):
        for side, other in (("home", "away"), ("away", "home")):
            a = g[(g["side"] == side) & (g["book"] == promo_book)]
            b = g[g["side"] == other]
            if len(b[b["book"] != promo_book]):          # hedge at another book when you can
                b = b[b["book"] != promo_book]
            if a.empty or b.empty:
                continue
            da = float(a["price"].max())
            hb = b.loc[b["price"].idxmax()]
            db = float(hb["price"])
            if kind == "bonus":
                win_a = amount * (da - 1)                  # bonus bets keep only the winnings
                hedge = win_a / db
                locked = hedge * (db - 1)                  # = win_a - hedge
            else:
                d_boost = float(boosted_price(da, boost))
                hedge = amount * d_boost / db
                locked = hedge * (db - 1) - amount         # cash bet: the stake is at risk too
            out.append(dict(game=f"{away}@{home}", bet_team=home if side == "home" else away, bet_book=promo_book,
                            bet_price=da, bet_stake=amount, hedge_team=away if side == "home" else home,
                            hedge_book=hb["book"], hedge_price=db, hedge_stake=hedge, locked=locked,
                            rate=locked / amount))
    res = pd.DataFrame(out, columns=cols)
    return res.sort_values("locked", ascending=False).drop_duplicates("game").head(n).reset_index(drop=True)


# --------------------------------------------------------------------------- Wong teasers

def wong_legs(lines: list, book: str = TEASER_BOOK, now_utc=None) -> pd.DataFrame:
    """Underdogs of +1.5 to +2.5 this week (spread at `book`, else the median of all books), with
    the game total; lower totals first (those legs hit more often)."""
    cols = ["game", "team", "label", "line", "teased", "total", "chance"]
    f = flatten(lines)
    if f.empty:
        return pd.DataFrame(columns=cols)
    f = _upcoming(f, now_utc)
    sp = f[f["market"] == "spreads"].dropna(subset=["point"])
    tot = f[(f["market"] == "totals") & (f["side"] == "over")].dropna(subset=["point"])
    rows = []
    for (home, away), g in sp.groupby(["home", "away"]):
        at = g[g["book"] == book]
        use = at if len(at) else g
        t = tot[(tot["home"] == home) & (tot["away"] == away)]
        tb = t[t["book"] == book]
        total = float((tb if len(tb) else t)["point"].median()) if len(t) else np.nan
        for side in ("home", "away"):
            pts = use.loc[use["side"] == side, "point"]
            if pts.empty:
                continue
            line = float(pts.median())
            if WONG_LO <= line <= WONG_HI:
                team = home if side == "home" else away
                low = np.isfinite(total) and total < WONG_TOTAL
                rows.append(dict(game=f"{away}@{home}", team=team, line=line, teased=line + 6, total=total,
                                 label=f"{TEAM_NAME.get(team, team)} +{line + 6:g} (from +{line:g})",
                                 chance=WONG_RATE_LOW_TOTAL if low else WONG_RATE))
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(["chance", "total"], ascending=[False, True]).reset_index(drop=True)


# --------------------------------------------------------------------------- sizing and the weekly slate

# Confidence tiers: (label shown, fraction of the Kelly stake to bet). Kelly stake = EV / (decimal odds - 1) of
# bankroll; a quarter of it allows for errors in the fair chances, a tenth for edges that are still unproven.
TIERS = {"math": ("Boost math", 0.25), "proven": ("Proven, 17 seasons", 0.25),
         "price": ("Priced above fair", 0.25), "experimental": ("Experimental", 0.10)}
MAX_STAKE = 0.03                        # never more than 3% of bankroll on one bet
COACH_FADE_MEETINGS, COACH_FADE_MARGIN = 3, 5.0
COACH_FADE_COVER = 0.54                 # backtest 56.3% (2002-2026, found in the same data): shrunk toward 52.4%


def kelly_stake(ev: float, price: float, bankroll: float, tier: str = "price") -> float:
    """Suggested stake in units: the tier's share of the Kelly stake, capped at MAX_STAKE of bankroll."""
    if not (np.isfinite(ev) and np.isfinite(price)) or ev <= 0 or price <= 1 or bankroll <= 0:
        return 0.0
    f = min(TIERS[tier][1] * ev / (price - 1), MAX_STAKE)
    return max(round(f * bankroll, 1), 0.1)


def best_spread(lines: list, books: list[str], home: str, away: str, side: str, now_utc=None) -> dict | None:
    """Best spread for one side among your sportsbooks: most points, then best price."""
    f = flatten(lines)
    if f.empty:
        return None
    f = _upcoming(f[(f["market"] == "spreads") & (f["home"] == home) & (f["away"] == away) & (f["side"] == side)], now_utc)
    f = f[f["book"].isin(books)] if books else f
    f = f.dropna(subset=["point", "price"])
    if f.empty:
        return None
    r = f.sort_values(["point", "price"], ascending=False).iloc[0]
    return dict(point=float(r["point"]), price=float(r["price"]), book=r["book"])


def coach_fade(raw: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """Head coaches' earlier meetings (2002 on, any teams). When one coach beat the spread by more than
    COACH_FADE_MARGIN points a game over COACH_FADE_MEETINGS+ meetings, the other coach's side covered 56.3%
    of the time in 2002-2026 (522 games). upcoming: home_team, away_team, home_coach, away_coach."""
    cols = ["game", "home", "away", "side", "team", "coach", "dominant", "meetings", "margin"]
    if raw is None or raw.empty or upcoming is None or upcoming.empty:
        return pd.DataFrame(columns=cols)
    p = raw[raw["result"].notna() & raw["spread_line"].notna() & (raw["season"] >= 2002)]
    ats = p["result"] - p["spread_line"]
    rows = []
    for g in upcoming.itertuples():
        a, b = g.away_coach, g.home_coach
        m = ((p["home_coach"] == a) & (p["away_coach"] == b)) | ((p["home_coach"] == b) & (p["away_coach"] == a))
        if m.sum() < COACH_FADE_MEETINGS:
            continue
        s = np.where(p.loc[m, "home_coach"] == a, 1.0, -1.0)
        avg = float(np.mean(ats[m].to_numpy() * s))
        if abs(avg) <= COACH_FADE_MARGIN:
            continue
        home_side = avg > 0                 # the away coach dominated: back the home coach
        rows.append(dict(game=f"{g.away_team}@{g.home_team}", home=g.home_team, away=g.away_team,
                         side="home" if home_side else "away", team=g.home_team if home_side else g.away_team,
                         coach=b if home_side else a, dominant=a if home_side else b, meetings=int(m.sum()),
                         margin=abs(avg)))
    return pd.DataFrame(rows, columns=cols)
