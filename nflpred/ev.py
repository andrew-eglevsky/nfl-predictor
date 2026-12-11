"""Expected-value bet finder.

1. Fair price: de-vig the sharpest books available (Pinnacle, Circa, ...) - or, if none are
   offered, the median across all books - and turn each market into an implied expected
   home margin / total. Using the margin distribution (key numbers included) we can then
   price ANY line, e.g. a soft book's -2.5 when the sharp book hangs -3.
2. Optional model blend: nudge the fair margin/total toward our own model's projection
   (weight 0 = trust the market completely; the backtest says the market is better).
3. EV per unit = P(win) * (decimal odds - 1) - P(loss)   (pushes return the stake)
4. Stake = kelly_fraction * Kelly * bankroll, capped at max_bet of bankroll.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .margins import (mean_from_moneyline, mean_from_spread, mean_from_total, moneyline_probs,
                      spread_probs, total_probs)
from .odds import DEFAULT_SHARP_BOOKS, decimal_to_american, devig


def implied_means(tw: pd.DataFrame, mmodel: dict, method: str = "power") -> pd.DataFrame:
    tw = tw.copy()
    q = np.c_[1 / tw["price_a"].to_numpy(float), 1 / tw["price_b"].to_numpy(float)]
    tw["overround"] = q.sum(axis=1) - 1
    tw["p_a"] = devig(q, method)[:, 0]
    tw["mu"] = np.nan
    for mk, fn in (("spreads", lambda d: mean_from_spread(d["p_a"], d["line"], mmodel)),
                   ("h2h", lambda d: mean_from_moneyline(d["p_a"], mmodel)),
                   ("totals", lambda d: mean_from_total(d["p_a"], d["line"], mmodel))):
        m = tw["market"] == mk
        if m.any():
            tw.loc[m, "mu"] = fn(tw[m])
    return tw


def fair_values(tw: pd.DataFrame, sharp_books=DEFAULT_SHARP_BOOKS) -> pd.DataFrame:
    """One fair expected margin/total per (event, market): mean over sharp books present,
    else the median over all books."""
    rows = []
    for (eid, mk), g in tw.groupby(["event_id", "market"]):
        present = [b for b in sharp_books if b in set(g["book"])]
        if present:
            best = present[0]   # list is ordered sharpest first (Pinnacle before LowVig/BetOnline)
            rows.append(dict(event_id=eid, market=mk, fair_mu=float(g.loc[g["book"] == best, "mu"].mean()),
                             source=best, n_books=len(g)))
        else:
            rows.append(dict(event_id=eid, market=mk, fair_mu=float(g["mu"].median()),
                             source="consensus", n_books=len(g)))
    return pd.DataFrame(rows)


def evaluate(tw: pd.DataFrame, fair: pd.DataFrame, mmodel: dict, model: pd.DataFrame | None = None,
             model_weight: float = 0.0) -> pd.DataFrame:
    """Every side at every book with P(win/push/loss), EV and Kelly fraction."""
    d = tw.merge(fair, on=["event_id", "market"], how="inner")
    d["mu_used"] = d["fair_mu"]
    if model is not None and model_weight > 0 and len(model):
        d = d.merge(model[["home", "away", "model_margin", "model_total"]], on=["home", "away"], how="left")
        own = np.where(d["market"] == "totals", d["model_total"], d["model_margin"])
        d["mu_used"] = np.where(pd.notna(own), (1 - model_weight) * d["fair_mu"] + model_weight * own, d["fair_mu"])

    pw_a = np.full(len(d), np.nan)
    pp = np.full(len(d), np.nan)
    pw_b = np.full(len(d), np.nan)
    for mk in ("spreads", "h2h", "totals"):
        m = (d["market"] == mk).to_numpy()
        if not m.any():
            continue
        mu = d.loc[m, "mu_used"].to_numpy(float)
        if mk == "spreads":
            a, p, b = spread_probs(mu, d.loc[m, "line"].to_numpy(float), mmodel)
        elif mk == "h2h":
            a, p, b = moneyline_probs(mu, mmodel)
        else:
            a, p, b = total_probs(mu, d.loc[m, "line"].to_numpy(float), mmodel)
        pw_a[m], pp[m], pw_b[m] = a, p, b

    sides = []
    for s, pw, pl, price in (("a", pw_a, pw_b, d["price_a"]), ("b", pw_b, pw_a, d["price_b"])):
        x = d.copy()
        x["side"] = d[f"side_{s}"]
        x["price"] = price.to_numpy(float)
        x["p_win"], x["p_push"], x["p_loss"] = pw, pp, pl
        sides.append(x)
    out = pd.concat(sides, ignore_index=True)
    b = out["price"] - 1
    out["ev"] = out["p_win"] * b - out["p_loss"]
    out["kelly"] = ((b * out["p_win"] - out["p_loss"]) / (b * (out["p_win"] + out["p_loss"]))).clip(lower=0)
    out["fair_price"] = 1 + out["p_loss"] / out["p_win"]
    out["american"] = decimal_to_american(out["price"]).round().astype(int)
    out["fair_american"] = decimal_to_american(out["fair_price"]).round().astype(int)
    out["selection"] = [_label(r) for r in out.itertuples()]
    return out


def _label(r) -> str:
    if r.market == "totals":
        return f"{r.side.title()} {r.line:g}"
    team = r.home if r.side == "home" else r.away
    if r.market == "h2h":
        return f"{team} ML"
    pts = -r.line if r.side == "home" else r.line   # ticket points for the chosen team
    return f"{team} PK" if pts == 0 else f"{team} {pts:+g}"


def pick_bets(cands: pd.DataFrame, bankroll: float, min_ev: float = 0.02, kelly_fraction: float = 0.25,
              max_bet: float = 0.02, books: list[str] | None = None, max_overround: float = 0.10) -> pd.DataFrame:
    c = cands.copy()
    if books:
        c = c[c["book"].isin(books)]
    c = c[(c["ev"] >= min_ev) & (c["overround"] <= max_overround)]
    # one bet per event/market/side: the best price
    c = c.sort_values("ev", ascending=False).drop_duplicates(["event_id", "market", "side"])
    c["stake"] = np.minimum(kelly_fraction * c["kelly"], max_bet) * bankroll
    c["stake"] = c["stake"].round(2)
    c = c[c["stake"] > 0]
    return c.sort_values(["commence_time", "ev"], ascending=[True, False])
