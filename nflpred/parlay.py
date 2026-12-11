"""Parlay math: why most parlays are bad bets, and when one isn't.

Independent legs multiply: payout = product of decimal odds; P(all win) = product of P(win).
Pushes drop a leg (it pays 1.0). So for legs with win/push probabilities p_i, q_i and odds d_i:

    expected return per $1 = product(p_i * d_i + q_i)      EV = that - 1

The bookmaker's cut compounds: -110 legs give up 4.5% on one leg, 8.9% on two, 17.0% on
four. A parlay of +EV legs compounds the edge too, with much more variance. Legs from the
SAME game are correlated; this math assumes independence and does not apply to them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .odds import decimal_to_american


def parlay(legs: pd.DataFrame) -> dict:
    """legs: columns price (decimal), p_win, p_push (optional), event_id (optional)."""
    d = legs["price"].to_numpy(float)
    p = legs["p_win"].to_numpy(float)
    q = legs["p_push"].fillna(0).to_numpy(float) if "p_push" in legs else np.zeros(len(legs))
    price = float(np.prod(d))
    exp_return = float(np.prod(p * d + q))
    p_all = float(np.prod(p))                       # every leg wins outright
    fair_price = float(np.prod((1 - q) / p)) if (p > 0).all() else np.nan   # break-even parlay odds
    same_game = "event_id" in legs and legs["event_id"].duplicated().any()
    b = price - 1
    kelly = max((b * p_all - (1 - p_all)) / b, 0.0) if b > 0 else 0.0
    return {"legs": len(legs), "price": price, "american": int(round(float(decimal_to_american(price)))),
            "p_all_win": p_all, "fair_price": fair_price,
            "fair_american": int(round(float(decimal_to_american(fair_price)))) if np.isfinite(fair_price) else None,
            "ev": exp_return - 1, "kelly": kelly, "same_game": bool(same_game),
            "singles_ev": float(np.mean(p * d + q - 1))}


def vig_by_legs(n_max: int = 8, price: float = 1 / 0.5238095) -> pd.DataFrame:
    """House edge on an n-leg parlay of fair 50/50 legs at -110."""
    rows = [{"legs": n, "house_edge": 1 - (0.5 * price) ** n} for n in range(1, n_max + 1)]
    return pd.DataFrame(rows)
