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

import itertools

from .margins import mean_from_spread, spread_probs
from .odds import DEFAULT_SHARP_BOOKS, devig, flatten, two_way
from .parlay import parlay
from .suggest import NO_PARLAYS, TEAM_NAME, _norm, market_view, td_book_prices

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


# --------------------------------------------------------------------------- spreads

def fair_spread(lines: list, model: dict, now_utc=None) -> pd.DataFrame:
    """Each game's fair expected home margin, from the sharpest book's spread with its cut removed
    (Pinnacle first, else the median of all books): home, away, mean, fair_source."""
    cols = ["home", "away", "mean", "fair_source"]
    f = flatten(lines)
    if f.empty:
        return pd.DataFrame(columns=cols)
    tw = two_way(_upcoming(f[f["market"] == "spreads"], now_utc))
    if tw.empty:
        return pd.DataFrame(columns=cols)
    tw["p_a"] = devig(np.c_[1 / tw["price_a"].to_numpy(float), 1 / tw["price_b"].to_numpy(float)], "power")[:, 0]
    tw["mu"] = mean_from_spread(tw["p_a"].to_numpy(float), tw["line"].to_numpy(float), model)
    rows = []
    for (home, away), g in tw.groupby(["home", "away"]):
        src = next((b for b in DEFAULT_SHARP_BOOKS if b in set(g["book"])), None)
        mu = float(g.loc[g["book"] == src, "mu"].iloc[0]) if src else float(g["mu"].median())
        rows.append(dict(home=home, away=away, mean=mu, fair_source=src or "consensus"))
    return pd.DataFrame(rows, columns=cols)


def spread_value(lines: list, books: list[str] | None, model: dict, min_ev: float = -1.0, half_points: bool = False,
                 now_utc=None) -> pd.DataFrame:
    """Every spread at your sportsbooks with its fair chance to cover (p_fair), to push (p_push) and expected
    value per 1 unit (a push returns the stake), best first. half_points: only lines that can't push."""
    cols = ["game", "home", "away", "side", "team", "point", "label", "book", "price", "p_fair", "p_push", "ev"]
    f = flatten(lines)
    if f.empty:
        return pd.DataFrame(columns=cols)
    f = _upcoming(f[(f["market"] == "spreads") & f["point"].notna()], now_utc)
    f = f[f["book"].isin(books)] if books else f
    fs = fair_spread(lines, model, now_utc)
    v = f[["home", "away", "side", "point", "book", "price"]].merge(fs, on=["home", "away"], how="inner")
    if half_points:
        v = v[v["point"] % 1 != 0]
    if v.empty:
        return pd.DataFrame(columns=cols)
    # line_home (+ = home favored): the home side's -3.5 is +3.5; the away side's +3.5 is the same game line
    line_home = np.where(v["side"] == "home", -v["point"], v["point"])
    win, push, lose = spread_probs(v["mean"].to_numpy(float), line_home, model)
    v["p_fair"] = np.where(v["side"] == "home", win, lose)
    v["p_push"] = push
    v["team"] = np.where(v["side"] == "home", v["home"], v["away"])
    v["game"] = v["away"] + "@" + v["home"]
    v["label"] = [f"{TEAM_NAME.get(t, t)} {pt:+g}".replace("-", "−") for t, pt in zip(v["team"], v["point"])]
    v["ev"] = v["p_fair"] * v["price"] + v["p_push"] - 1
    v = v.sort_values("ev", ascending=False)
    return v[v["ev"] >= min_ev][cols].reset_index(drop=True)


def game_pool(lines: list, books: list[str] | None, model: dict, games: set | None = None):
    """One pool of moneyline and spread legs for parlays: (legs, prices).
    legs: leg, game, kind, label, p_fair, p_win (= p_fair); prices: leg, book, price.
    Spread legs on whole-number lines are left out: a push would drop a leg and change the payout."""
    ml = ml_value(lines, books or [], -1.0)
    sp = spread_value(lines, books, model, half_points=True)
    ml = ml.assign(kind="ML", leg="ML|" + ml["game"] + "|" + ml["side"])
    sp = sp.assign(kind="Spread", leg="SP|" + sp["game"] + "|" + sp["side"] + "|" + sp["point"].astype(str))
    both = pd.concat([ml, sp], ignore_index=True)
    if games is not None:
        both = both[both["game"].isin(games)]
    legs = both.drop_duplicates("leg")[["leg", "game", "kind", "label", "p_fair"]].assign(p_win=lambda x: x["p_fair"])
    return legs.reset_index(drop=True), both[["leg", "book", "price"]].drop_duplicates(["leg", "book"])


# --------------------------------------------------------------------------- the parlay to bet

def best_parlays(legs: pd.DataFrame, book_prices: pd.DataFrame, keys: list[str], boost: float = 0.0,
                 min_legs: int = 2, max_legs: int = 6, pool_size: int = 18, per_game: int = 2, n: int = 3,
                 max_leg_price: float | None = None, max_ev: float = 0.25, min_leg_edge: float = 0.01) -> list[dict]:
    """The parlays worth betting, best first, each at ONE sportsbook with one leg per game.

    Ranked by expected profit for the risk taken, EV / (boosted price x sd of a hit): the parlay that
    grows a bankroll fastest when staked by Kelly. Only parlays with positive expected value at FAIR
    chances (p_fair, with your boost) qualify; without a boost every leg must itself beat its fair price
    by min_leg_edge.
    Legs priced far above their chance (EV > max_ev) are treated as stale and skipped.
    In 2010-2026 tests this picked 3-leg parlays of favorites (scripts/track_record.py)."""
    extra = [c for c in ("tag", "kind") if c in legs]
    base = legs.dropna(subset=["p_fair"])[keys + ["game", "label", "p_win", "p_fair"] + extra].drop_duplicates(keys)
    bp = book_prices[~book_prices["book"].isin(NO_PARLAYS)].merge(base, on=keys, how="inner")
    if max_leg_price is not None:
        bp = bp[bp["price"] <= max_leg_price]
    bp = bp.assign(leg_value=bp["p_fair"] * bp["price"])
    bp = bp[bp["leg_value"] - 1 <= max_ev]
    if boost <= 0:
        bp = bp[bp["leg_value"] > 1 + min_leg_edge]
    found = {}
    for bk, g in bp.groupby("book"):
        pool = (g.sort_values("leg_value", ascending=False).groupby("game").head(per_game)
                 .head(pool_size).reset_index(drop=True))
        if len(pool) < max(2, min_legs):
            continue
        f, d = pool["p_fair"].to_numpy(float), pool["price"].to_numpy(float)
        gcode = pd.factorize(pool["game"])[0]
        for k in range(max(2, min_legs), min(max_legs, len(pool)) + 1):
            c = np.array(list(itertools.combinations(range(len(pool)), k)), dtype=np.int16).reshape(-1, k)
            gs = np.sort(gcode[c], axis=1)
            c = c[(np.diff(gs, axis=1) != 0).all(axis=1)]
            if not len(c):
                continue
            pa, pr = f[c].prod(axis=1), d[c].prod(axis=1)
            bpr = 1 + (pr - 1) * (1 + boost)
            ev = pa * bpr - 1
            ok = ev > 0
            if not ok.any():
                continue
            score = ev[ok] / (bpr[ok] * np.sqrt(pa[ok] * (1 - pa[ok])))
            for i in np.argsort(-score)[: n * 4]:
                idx = c[ok][i]
                key = frozenset(pool["label"].to_numpy()[idx])
                cur = found.get(key)
                if cur is None or (score[i], pr[ok][i]) > (cur[0], cur[1]):
                    found[key] = (float(score[i]), float(pr[ok][i]), bk, idx, pool)
    out = []
    for score, price, bk, idx, pool in sorted(found.values(), key=lambda t: (t[0], t[1]), reverse=True)[:n]:
        chosen = pool.iloc[list(idx)].reset_index(drop=True)
        r = parlay(chosen.assign(p_push=0.0))
        pf = float(np.prod(chosen["p_fair"].to_numpy(float)))
        r.update(legs_df=chosen, book=bk, score=score, p_fair_all=pf, fair_complete=True,
                 boost_needed=(1 / pf - 1) / (r["price"] - 1) - 1 if pf > 0 and r["price"] > 1 else np.nan,
                 ev_boosted=pf * (1 + (r["price"] - 1) * (1 + boost)) - 1)
        out.append(r)
    return out
