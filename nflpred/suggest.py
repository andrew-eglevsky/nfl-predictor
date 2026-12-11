"""Building blocks for the simple app: best moneyline prices, touchdown chances per player,
and suggested parlays (one leg per game, so legs are independent).

Chances come from the best information available:
  * team win chance  = the project's blend of betting market + model (weekly_picks)
  * touchdown chance = the sportsbooks' consensus price with the bookmaker's cut removed
                       (Pinnacle's two-way price when posted), i.e. the market's own estimate
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .odds import DEFAULT_SHARP_BOOKS, TEAM_ABBR, decimal_to_american, devig, flatten, two_way
from .parlay import parlay
from .props import consensus_fair, flatten_props

TEAM_NAME = {v: k for k, v in TEAM_ABBR.items()}


def american(d) -> str:
    if d is None or not np.isfinite(d):
        return "n/a"
    a = int(round(float(decimal_to_american(d))))
    return f"{a:+d}"


# ----------------------------------------------------------------------------- moneylines

def ml_prices(events: list, books: list[str] | None = None) -> pd.DataFrame:
    """Best moneyline price for each team, among the given books."""
    f = flatten(events)
    if f.empty:
        return pd.DataFrame(columns=["home", "away", "side", "price", "book"])
    f = f[f["market"] == "h2h"]
    if books:
        f = f[f["book"].isin(books)]
    best = f.sort_values("price", ascending=False).drop_duplicates(["home", "away", "side"])
    return best[["home", "away", "side", "price", "book"]]


def market_view(events: list, sharp_books=DEFAULT_SHARP_BOOKS) -> pd.DataFrame:
    """Live market per game: no-vig home win chance, home spread (+ = home favored) and total,
    from the sharpest book that posts each market (Pinnacle first), else the median of all books.
    This moves within minutes of injury and quarterback news."""
    flat = flatten(events)
    cols = ["home", "away", "p_home_mkt", "mkt_source", "live_spread", "live_total"]
    if flat.empty:
        return pd.DataFrame(columns=cols)
    tw = two_way(flat)
    if tw.empty:
        return pd.DataFrame(columns=cols)
    q = np.c_[1 / tw["price_a"].to_numpy(float), 1 / tw["price_b"].to_numpy(float)]
    tw["p_a"] = devig(q, "power")[:, 0]
    rows = []
    for _, g in tw.groupby("event_id"):
        def pick(mk, col):
            x = g[g["market"] == mk]
            if x.empty:
                return np.nan, None
            for b in sharp_books:
                if b in set(x["book"]):
                    return float(x.loc[x["book"] == b, col].iloc[0]), b
            return float(x[col].median()), "consensus"
        p, src = pick("h2h", "p_a")
        sp, _ = pick("spreads", "line")
        tot, _ = pick("totals", "line")
        rows.append(dict(home=g["home"].iloc[0], away=g["away"].iloc[0], p_home_mkt=p, mkt_source=src,
                         live_spread=sp, live_total=tot))
    return pd.DataFrame(rows, columns=cols)


SOURCES = {"model": "Your model", "blend": "Your model + Vegas line", "market": "Vegas (betting market)"}


def ml_legs(picks: pd.DataFrame, prices: pd.DataFrame, market: pd.DataFrame | None = None,
            source: str = "market") -> pd.DataFrame:
    """Both teams of every game. Where p_win comes from:
    "model"  - your stats model only (no betting lines as inputs)
    "blend"  - your stats blended with the betting line (the best-tested combination)
    "market" - live no-vig market chance when odds are loaded, else the blend
    p_model holds the chosen model number; p_market the market's, when loaded."""
    col = "stats_home_win_prob" if source == "model" and "stats_home_win_prob" in picks else "home_win_prob"
    rows = []
    for r in picks.itertuples():
        ph = float(getattr(r, col))
        for side, team, p in (("home", r.home, ph), ("away", r.away, 1 - ph)):
            rows.append(dict(game=f"{r.away}@{r.home}", home=r.home, away=r.away, side=side, team=team,
                             label=f"{TEAM_NAME.get(team, team)} to win", p_model=float(p)))
    legs = pd.DataFrame(rows).merge(prices, on=["home", "away", "side"], how="left")
    legs["p_market"] = np.nan
    if market is not None and len(market):
        m = market[["home", "away", "p_home_mkt"]]
        legs = legs.merge(m, on=["home", "away"], how="left")
        legs["p_market"] = np.where(legs["side"] == "home", legs["p_home_mkt"], 1 - legs["p_home_mkt"])
        legs = legs.drop(columns="p_home_mkt")
    legs["p_win"] = legs["p_market"].fillna(legs["p_model"]) if source == "market" else legs["p_model"]
    legs["ev"] = legs["p_win"] * legs["price"] - 1
    return legs


# ----------------------------------------------------------------------------- touchdowns

def _norm(name: str) -> str:
    import re
    s = re.sub(r"[.'\-]", "", str(name).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def td_table(event_odds: list, books: list[str] | None = None, roster: pd.DataFrame | None = None,
             kalshi: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player: game, team (from roster), chance to score, best price + book.

    Chance to score: Kalshi's live mid price when it has a tight market for the player (the most
    accurate touchdown chances in our 2026 test), else the sharpest sportsbook's no-vig price,
    else the median across books. Kalshi's after-fee price counts as a place to bet when 'kalshi'
    is among `books` (or no books are chosen)."""
    key = ["home", "away", "player"]
    wide = flatten_props(event_odds) if event_odds else pd.DataFrame()
    if len(wide):
        w, _ = consensus_fair(wide)
        sharp = w[w["fair_source"] == "sharp"].groupby(key)["p_fair"].first()
        med = w.groupby(key)["p_book"].median()
        p = sharp.reindex(med.index).fillna(med).rename("p_books")
        pool = w[w["book"].isin(books)] if books else w
        best = (pool.dropna(subset=["price_yes"]).sort_values("price_yes", ascending=False)
                    .drop_duplicates(key).set_index(key)[["price_yes", "book"]])
        t = pd.concat([p, best], axis=1).reset_index().rename(columns={"price_yes": "price"})
    else:
        t = pd.DataFrame(columns=key + ["p_books", "price", "book"])
    t["p_kalshi"] = np.nan
    if kalshi is not None and len(kalshi):
        k = kalshi.assign(nk=kalshi["player"].map(_norm))
        k = k.sort_values("volume", ascending=False).drop_duplicates(["home", "away", "nk"])
        t["nk"] = t["player"].map(_norm)
        t = t.drop(columns="p_kalshi").merge(k[["home", "away", "nk", "p_kalshi", "price_kalshi"]],
                                            on=["home", "away", "nk"], how="outer")
        t["player"] = t["player"].fillna(t["nk"].map(dict(zip(k["nk"], k["player"]))))
        use_k = books is None or not books or "kalshi" in books
        if use_k:
            better = t["price_kalshi"].notna() & (t["price"].isna() | (t["price_kalshi"] > t["price"]))
            t.loc[better, "price"] = t.loc[better, "price_kalshi"]
            t.loc[better, "book"] = "kalshi"
        t = t.drop(columns=["nk", "price_kalshi"])
    t["p_win"] = t["p_kalshi"].fillna(t["p_books"])
    t["p_source"] = np.where(t["p_kalshi"].notna(), "Kalshi", "sportsbooks")
    t = t.dropna(subset=["p_win"])
    t["game"] = t["away"] + "@" + t["home"]
    t["team"] = None
    if roster is not None and len(roster):
        r = roster.assign(key=roster["full_name"].map(_norm)).drop_duplicates("key")
        t["key"] = t["player"].map(_norm)
        t = t.merge(r[["key", "team"]].rename(columns={"team": "roster_team"}), on="key", how="left")
        t["team"] = t["roster_team"]
        # keep the team only if it is one of the two teams in this game
        ok = (t["team"] == t["home"]) | (t["team"] == t["away"])
        t.loc[~ok, "team"] = None
        t = t.drop(columns=["key", "roster_team"])
    t["label"] = t["player"] + " to score"
    t["ev"] = t["p_win"] * t["price"] - 1
    return t.sort_values(["game", "p_win"], ascending=[True, False]).reset_index(drop=True)


# ----------------------------------------------------------------------------- parlays

def suggest(legs: pd.DataFrame, k: int, mode: str = "likely", min_p: float = 0.0,
            max_price: float | None = None) -> dict | None:
    """Best k-leg parlay, one leg per game. mode 'likely' = highest chance each leg hits;
    'value' = best price relative to the chance (highest expected value)."""
    pool = legs.dropna(subset=["price", "p_win"])
    pool = pool[pool["p_win"] >= min_p]
    if max_price is not None:
        pool = pool[pool["price"] <= max_price]
    if mode == "value":
        pool = pool[pool["ev"] <= 0.25]   # a leg "worth" more than +25% is almost always a stale price
    pool = pool.sort_values("p_win" if mode == "likely" else "ev", ascending=False).drop_duplicates("game")
    if len(pool) < k:
        return None
    chosen = pool.head(k).reset_index(drop=True)
    r = parlay(chosen.assign(p_push=0.0))
    r["legs_df"] = chosen
    return r


def value_label(ev: float) -> str:
    if ev >= 0.02:
        return f"Good value (+{ev:.0%} expected)"
    if ev >= -0.04:
        return f"Fair price ({ev:+.0%} expected)"
    return f"Costly ({ev:+.0%} expected: the bookmaker's cut adds up)"


def value_badge(ev: float) -> tuple[str, str]:
    """(css class, short text) for a value badge."""
    if ev >= 0.02:
        return "good", f"Good value +{ev:.0%}"
    if ev >= -0.04:
        return "fair", f"Fair price {ev:+.0%}"
    return "costly", f"Costly {ev:+.0%}"


# ----------------------------------------------------------------------------- many suggestions

def top_parlays(legs: pd.DataFrame, k: int, objective: str = "likely", n: int = 3, pool_size: int = 10,
                min_p: float = 0.0, max_leg_price: float | None = None, min_total_price: float | None = None,
                need_kinds: tuple = ()) -> list[dict]:
    """Up to n different k-leg parlays (one leg per game), ranked by objective:
    'likely'  = highest chance all legs hit
    'value'   = highest expected value (payout vs true chance)
    With min_total_price, only parlays paying at least that much (decimal) qualify.
    need_kinds: each listed leg kind (e.g. 'ML', 'TD') must appear at least once."""
    import itertools
    pool = legs.dropna(subset=["price", "p_win"])
    pool = pool[(pool["p_win"] >= min_p) & (pool["ev"] <= 0.25)]
    if max_leg_price is not None:
        pool = pool[pool["price"] <= max_leg_price]
    key = "p_win" if objective == "likely" else "ev"
    if need_kinds and "kind" in pool:
        per = max(pool_size // len(need_kinds), k)
        pool = pd.concat([pool[pool["kind"] == kd].sort_values(key, ascending=False).drop_duplicates("game").head(per)
                          for kd in need_kinds])
    else:
        pool = pool.sort_values(key, ascending=False).drop_duplicates("game").head(pool_size)
    pool = pool.reset_index(drop=True)
    if len(pool) < k:
        return []
    p, d, g = pool["p_win"].to_numpy(), pool["price"].to_numpy(), pool["game"].to_numpy()
    kinds = pool["kind"].to_numpy() if "kind" in pool else None
    scored = []
    for combo in itertools.combinations(range(len(pool)), k):
        idx = list(combo)
        if len(set(g[idx])) < k:
            continue
        if need_kinds and kinds is not None and not all(kd in set(kinds[idx]) for kd in need_kinds):
            continue
        price = float(np.prod(d[idx]))
        if min_total_price is not None and price < min_total_price:
            continue
        p_all = float(np.prod(p[idx]))
        ev = float(np.prod(p[idx] * d[idx]) - 1)
        scored.append((p_all if objective == "likely" else ev, idx))
    scored.sort(key=lambda t: t[0], reverse=True)
    out = []
    for _, idx in scored[:n]:
        chosen = pool.iloc[idx].reset_index(drop=True)
        r = parlay(chosen.assign(p_push=0.0))
        r["legs_df"] = chosen
        out.append(r)
    return out


# ----------------------------------------------------------------------------- same-book parlays by risk

# (name, lowest payout, highest payout) as decimal odds: 2.0 = +100, 3.0 = +200, 6.0 = +500 ...
RISK_TIERS = {
    "ML": [("Safer", 2.0, 3.0), ("Balanced", 3.0, 6.0), ("Long Shot", 6.0, 16.0)],
    "TD": [("Safer", 3.0, 7.0), ("Balanced", 7.0, 16.0), ("Long Shot", 16.0, 51.0)],
}
NO_PARLAYS = {"kalshi"}          # exchanges that don't take parlays


def ml_book_prices(events: list, books: list[str] | None = None) -> pd.DataFrame:
    """Every book's moneyline price for every team: home, away, side, book, price."""
    f = flatten(events)
    if f.empty:
        return pd.DataFrame(columns=["home", "away", "side", "book", "price"])
    f = f[f["market"] == "h2h"]
    if books:
        f = f[f["book"].isin(books)]
    return f[["home", "away", "side", "book", "price"]].drop_duplicates(["home", "away", "side", "book"])


def apply_td_model(td: pd.DataFrame, model: pd.DataFrame, picks: pd.DataFrame, min_p: float = 0.02) -> pd.DataFrame:
    """Touchdown rows whose chance to score comes from YOUR touchdown model (td_model.upcoming_probs),
    with the best sportsbook / Kalshi price attached where one exists. Same columns as td_table, plus
    p_market (the market's chance, for reference). Players the model has no usage for are left out."""
    cols = ["home", "away", "player", "game", "team", "label", "p_win", "price", "book", "ev", "p_market", "p_source",
            "player_id", "p_kalshi"]
    if model is None or not len(model):
        return pd.DataFrame(columns=cols)
    m = model.merge(picks[["game_id", "home", "away"]], on="game_id", how="inner")
    m = m[m["p_model"] >= min_p].copy()
    m["key"] = m["player"].map(_norm)
    if td is not None and len(td):
        t = td.assign(key=td["player"].map(_norm))
        t = t[["home", "away", "key", "player", "price", "book", "p_win"] + (["p_kalshi"] if "p_kalshi" in t else [])]
        t = t.rename(columns={"player": "mkt_player", "p_win": "p_market"}).drop_duplicates(["home", "away", "key"])
        m = m.merge(t, on=["home", "away", "key"], how="left")
        m["player"] = m["mkt_player"].fillna(m["player"])     # the sportsbooks' spelling, so parlays find prices
    else:
        m["price"] = m["book"] = m["p_market"] = np.nan
    if "p_kalshi" not in m:
        m["p_kalshi"] = np.nan
    m["game"] = m["away"] + "@" + m["home"]
    m["team"] = m["model_team"].where((m["model_team"] == m["home"]) | (m["model_team"] == m["away"]))
    m["p_win"] = m["p_model"]
    m["p_source"] = "your model"
    m["label"] = m["player"] + " to score"
    m["ev"] = m["p_win"] * m["price"] - 1
    return m[cols].sort_values(["game", "p_win"], ascending=[True, False]).reset_index(drop=True)


def td_book_prices(event_odds: list, books: list[str] | None = None) -> pd.DataFrame:
    """Every book's anytime-touchdown Yes price: home, away, player, book, price."""
    w = flatten_props(event_odds) if event_odds else pd.DataFrame()
    if w.empty:
        return pd.DataFrame(columns=["home", "away", "player", "book", "price"])
    if books:
        w = w[w["book"].isin(books)]
    w = w.dropna(subset=["price_yes"]).rename(columns={"price_yes": "price"})
    return w[["home", "away", "player", "book", "price"]].drop_duplicates(["home", "away", "player", "book"])


def risk_parlays(legs: pd.DataFrame, book_prices: pd.DataFrame, keys: list[str], tiers: list[tuple],
                 max_legs: int = 6, pool_size: int = 18, per_game: int = 2, n: int = 3,
                 max_leg_price: float | None = None, objective: str = "likely", boost: float = 0.0,
                 min_legs: int = 2) -> dict:
    """For each risk tier, the n best parlays whose payout falls in the tier's range.

    objective "likely": the parlays most likely to hit (chances from p_win).
    objective "value":  the parlays with the highest expected value at FAIR chances (p_fair: the
      sharp no-vig price / Kalshi), with your profit boost applied; only parlays worth more than they
      cost are kept, and without a boost every leg must itself beat the fair price.
    Every parlay uses ONE sportsbook's prices (a parlay is placed at one book); when the same legs
    are available at several books, the best-paying book is used. One leg per game. Legs priced
    far above their chance (expected value > 25%) are treated as stale and skipped.
    legs: keys + game, label, p_win (and p_fair, tag when present). Returns {tier: [parlay dicts
    with 'book', 'p_fair_all', 'boost_needed', 'ev_boosted']}."""
    import itertools
    out = {name: [] for name, _, _ in tiers}
    extra = [c for c in ("tag", "p_fair") if c in legs]
    base = legs.dropna(subset=["p_win"])[keys + ["game", "label", "p_win"] + extra].drop_duplicates(keys)
    if "p_fair" not in base:
        base["p_fair"] = np.nan
    base["pf"] = base["p_fair"].fillna(base["p_win"])
    value = objective == "value"
    if value:
        base = base.dropna(subset=["p_fair"])
    bp = book_prices[~book_prices["book"].isin(NO_PARLAYS)].merge(base, on=keys, how="inner")
    if max_leg_price is not None:
        bp = bp[bp["price"] <= max_leg_price]
    rank_p = "pf" if value else "p_win"
    bp = bp[(bp[rank_p] * bp["price"] - 1) <= 0.25]
    if value and boost <= 0:
        bp = bp[bp["pf"] * bp["price"] > 1]
    if bp.empty:
        return out
    bp = bp.assign(leg_value=bp["pf"] * bp["price"])
    found = {name: {} for name, _, _ in tiers}
    for bk, g in bp.groupby("book"):
        pool = (g.sort_values("leg_value" if value else "p_win", ascending=False).groupby("game").head(per_game)
                 .head(pool_size).reset_index(drop=True))
        p, d, f = pool["p_win"].to_numpy(float), pool["price"].to_numpy(float), pool["pf"].to_numpy(float)
        gm, lab = pool["game"].to_numpy(), pool["label"].to_numpy()
        for k in range(max(2, min_legs), min(max_legs, len(pool)) + 1):
            for idx in itertools.combinations(range(len(pool)), k):
                ix = list(idx)
                if len(set(gm[ix])) < k:
                    continue
                price = float(np.prod(d[ix]))
                for name, lo, hi in tiers:
                    if lo <= price < hi:
                        if value:
                            score = float(np.prod(f[ix])) * (1 + (price - 1) * (1 + boost))
                            if score <= 1:
                                break
                        else:
                            score = float(np.prod(p[ix]))
                        key = frozenset(lab[ix])
                        cur = found[name].get(key)
                        if cur is None or price > cur[1]:
                            found[name][key] = (score, price, bk, ix, pool)
                        break
    for name in out:
        ranked = sorted(found[name].values(), key=lambda t: (t[0], t[1]), reverse=True)[:n]
        for score, price, bk, idx, pool in ranked:
            chosen = pool.iloc[idx].reset_index(drop=True)
            r = parlay(chosen.assign(p_push=0.0))
            r["legs_df"], r["book"] = chosen, bk
            pf_all = float(np.prod(chosen["pf"].to_numpy(float)))
            r["p_fair_all"] = pf_all
            r["fair_complete"] = bool(chosen["p_fair"].notna().all())
            r["boost_needed"] = (1 / pf_all - 1) / (r["price"] - 1) - 1 if pf_all > 0 and r["price"] > 1 else np.nan
            r["ev_boosted"] = pf_all * (1 + (r["price"] - 1) * (1 + boost)) - 1
            out[name].append(r)
    return out


def value_singles(legs: pd.DataFrame, min_ev: float, max_price: float | None = None) -> pd.DataFrame:
    """Single bets whose best price beats the true chance."""
    x = legs.dropna(subset=["price", "p_win"])
    x = x[(x["ev"] >= min_ev) & (x["ev"] <= 0.25)]
    if max_price is not None:
        x = x[x["price"] <= max_price]
    return x.sort_values("ev", ascending=False)
