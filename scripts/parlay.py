#!/usr/bin/env python3
"""Check a parlay: real odds, fair odds and expected value.

    python scripts/parlay.py -110:0.55 +150:0.42 -200:0.69
    (each leg = American odds : your fair win probability, e.g. from find_ev_bets / td_props output)

Legs must be from different games: same-game legs are correlated and this math doesn't apply.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred.odds import american_to_decimal  # noqa: E402
from nflpred.parlay import parlay, vig_by_legs  # noqa: E402


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        print(vig_by_legs(8).assign(house_edge=lambda d: (d["house_edge"] * 100).round(1)).to_string(index=False))
        return
    rows = []
    for leg in sys.argv[1:]:
        odds, prob = leg.split(":")
        rows.append({"price": float(american_to_decimal(float(odds))), "p_win": float(prob)})
    r = parlay(pd.DataFrame(rows))
    print(f"{r['legs']} legs: pays {r['american']:+d}; fair odds {r['fair_american']:+d}; "
          f"chance all win {r['p_all_win']:.1%}; expected value {r['ev']:+.1%} per $1 "
          f"(average single leg {r['singles_ev']:+.1%}).")
    print("Positive: the parlay compounds a real edge (with big swings)." if r["ev"] > 0 else
          "Negative: this loses money over time; the cut on each leg multiplies.")


if __name__ == "__main__":
    main()
