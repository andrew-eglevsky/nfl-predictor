#!/usr/bin/env python3
"""Render the app's pieces with sample numbers (no Streamlit needed) to check the design in a
browser: output/ui_preview.html (Matchups), ui_preview_ml.html (ML Parlays), ui_preview_td.html
(TD Parlays). The sample games, players and prices are made up.

    python3 scripts/ui_preview.py && open output/ui_preview.html
"""
from __future__ import annotations

import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nflpred import config, ui  # noqa: E402

STAKE = 1
NAMES = {"DAL": "Dallas Cowboys", "PHI": "Philadelphia Eagles", "ATL": "Atlanta Falcons", "NO": "New Orleans Saints",
         "BUF": "Buffalo Bills", "NE": "New England Patriots", "KC": "Kansas City Chiefs", "LV": "Las Vegas Raiders",
         "DET": "Detroit Lions", "CHI": "Chicago Bears", "GB": "Green Bay Packers", "MIN": "Minnesota Vikings",
         "BAL": "Baltimore Ravens", "PIT": "Pittsburgh Steelers", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
         "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "TEN": "Tennessee Titans",
         "LAC": "Los Angeles Chargers", "DEN": "Denver Broncos", "SF": "San Francisco 49ers", "SEA": "Seattle Seahawks",
         "LA": "Los Angeles Rams", "ARI": "Arizona Cardinals", "TB": "Tampa Bay Buccaneers", "CAR": "Carolina Panthers",
         "MIA": "Miami Dolphins", "NYJ": "New York Jets", "NYG": "New York Giants", "WAS": "Washington Commanders"}
SLATE = [  # kickoff, away, home, home win chance, projected, spread, total
    (datetime(2026, 12, 10, 20, 15), "DAL", "PHI", .64, "PHI 24, DAL 20", "PHI −3.5", "44.5"),
    (datetime(2026, 12, 13, 13, 0), "ATL", "NO", .53, "NO 22, ATL 21", "NO −1.5", "43.5"),
    (datetime(2026, 12, 13, 13, 0), "NE", "BUF", .78, "BUF 27, NE 17", "BUF −9.5", "44.5"),
    (datetime(2026, 12, 13, 13, 0), "CHI", "DET", .71, "DET 28, CHI 21", "DET −6.5", "49.5"),
    (datetime(2026, 12, 13, 13, 0), "PIT", "BAL", .66, "BAL 24, PIT 19", "BAL −4.5", "42.5"),
    (datetime(2026, 12, 13, 13, 0), "CLE", "CIN", .69, "CIN 26, CLE 19", "CIN −6", "45.5"),
    (datetime(2026, 12, 13, 13, 0), "IND", "HOU", .58, "HOU 23, IND 20", "HOU −3", "43"),
    (datetime(2026, 12, 13, 13, 0), "TEN", "JAX", .55, "JAX 21, TEN 20", "JAX −1.5", "41.5"),
    (datetime(2026, 12, 13, 13, 0), "CAR", "TB", .70, "TB 26, CAR 18", "TB −6.5", "44"),
    (datetime(2026, 12, 13, 13, 0), "NYG", "WAS", .63, "WAS 23, NYG 19", "WAS −3.5", "42.5"),
    (datetime(2026, 12, 13, 16, 5), "ARI", "LA", .61, "LA 25, ARI 21", "LA −3", "46.5"),
    (datetime(2026, 12, 13, 16, 25), "DEN", "LAC", .52, "LAC 21, DEN 20", "LAC −1", "41"),
    (datetime(2026, 12, 13, 16, 25), "LV", "KC", .82, "KC 27, LV 15", "KC −11", "42.5"),
    (datetime(2026, 12, 13, 16, 25), "NYJ", "MIA", .57, "MIA 22, NYJ 19", "MIA −2.5", "41.5"),
    (datetime(2026, 12, 13, 20, 20), "SEA", "SF", .56, "SF 24, SEA 21", "SF −2.5", "45.5"),
    (datetime(2026, 12, 14, 20, 15), "MIN", "GB", .54, "GB 23, MIN 22", "GB −1", "44.5"),
]
BOOKS = ["DraftKings", "FanDuel"]
PLAYERS = [  # game index, team, player, chance to score, American odds
    (0, "PHI", "Saquon Barkley", .49, "-105"), (0, "PHI", "Jalen Hurts", .38, "+150"), (0, "PHI", "A.J. Brown", .33, "+190"),
    (0, "PHI", "Dallas Goedert", .19, "+400"), (0, "DAL", "CeeDee Lamb", .36, "+165"), (0, "DAL", "Javonte Williams", .34, "+180"),
    (0, "DAL", "George Pickens", .31, "+200"), (0, "DAL", "Jake Ferguson", .22, "+320"),
    (3, "DET", "Jahmyr Gibbs", .52, "-120"), (3, "DET", "Amon-Ra St. Brown", .40, "+135"),
    (2, "BUF", "James Cook", .50, "-110"), (2, "BUF", "Josh Allen", .37, "+155"),
    (4, "BAL", "Derrick Henry", .51, "-115"), (5, "CIN", "Ja'Marr Chase", .42, "+125"), (5, "CIN", "Chase Brown", .40, "+135"),
    (1, "ATL", "Bijan Robinson", .47, "+100"), (10, "LA", "Kyren Williams", .45, "+110"), (10, "LA", "Puka Nacua", .39, "+145"),
    (14, "SF", "Christian McCaffrey", .48, "-105"),
]
PREVIEW_CSS = """<style>
.fake-tabs { display: flex; gap: 32px; border-bottom: 1px solid var(--edge); margin: 22px 0 6px; }
.fake-tabs span { font-size: 17px; padding: 0 0 12px; }
.fake-tabs .on { color: var(--copper-ink); box-shadow: inset 0 -2px 0 var(--copper); }
.cols { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; align-items: start; }
@media (max-width: 760px) { .cols { grid-template-columns: 1fr; } }
</style>"""


def american(p, vig=0.045):
    q = p * (1 + vig / 2)
    return f"-{round(100 * q / (1 - q))}" if q >= .5 else f"+{round(100 * (1 - q) / q)}"


def dec(odds: str) -> float:
    o = int(odds)
    return 1 + (100 / -o if o < 0 else o / 100)


def us(d: float) -> str:
    return f"+{round((d - 1) * 100)}" if d >= 2 else f"−{round(100 / (d - 1))}"


def pay(odds: str) -> str:
    return f"{ui.stake_text(STAKE)} wins {ui.money(STAKE * (dec(odds) - 1))}"


def badge(ev: float):
    return ("good", f"Good value +{ev:.0%}") if ev >= .02 else \
        ("fair", f"Fair price {ev:+.0%}".replace("-", "−")) if ev >= -.04 else ("costly", f"Costly {ev:+.0%}".replace("-", "−"))


def page(tab: int, body: str) -> str:
    tabs = "".join(f"<span class='{'on' if i == tab else ''}'>{t}</span>"
                   for i, t in enumerate(["Matchups", "ML Parlays", "TD Parlays"]))
    head = ui.header(15, ui.date_range(SLATE[0][0], SLATE[-1][0]),
                     "Win chances and scores come from your model, touchdown chances from your touchdown model. "
                     "Payouts are in units (your bet size) at the best price at your sportsbooks.")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>NFL Week preview</title>{ui.CSS}{PREVIEW_CSS}</head><body class='stApp' style='margin:0'>"
            f"<div class='block-container' style='margin:0 auto;padding:40px 28px 56px'>{head}"
            f"<div class='fake-tabs'>{tabs}</div>{body}</div></body></html>")


def matchups() -> str:
    days: dict[str, list[str]] = {}
    for i, (t, a, h, ph, proj, spread, total) in enumerate(SLATE):
        pa = 1 - ph
        oa, oh = american(pa), american(ph)
        tds, flag, qbs = "", "", ""
        if i == 0:
            blocks = []
            for team in (a, h):
                rows = [{"player": n, "p": p, "odds": ui.odds_text(o, BOOKS[k % 2]), "pay": pay(o)}
                        for k, (g, tm, n, p, o) in enumerate(PLAYERS) if g == i and tm == team]
                blocks.append(ui.td_rows(NAMES[team], sorted(rows, key=lambda r: -r["p"])))
            tds, qbs = ui.td_columns(blocks), "Dak Prescott and Jalen Hurts"
        if i == 1:
            flag = ("Our model has the Saints at 61%, the market 53%. A gap this size usually means quarterback or "
                    "injury news the model hasn't seen yet, so the market number is shown.")
        row = ui.matchup_row(kickoff=t, away_name=NAMES[a], home_name=NAMES[h], p_away=pa, p_home=ph,
                             away_odds=ui.odds_text(oa, BOOKS[i % 2]), home_odds=ui.odds_text(oh, BOOKS[(i + 1) % 2]),
                             away_pay=pay(oa), home_pay=pay(oh), projected=proj, spread=spread, total=total,
                             qbs=qbs, flag=flag, tds=tds)
        if i == 0:
            row = row.replace("<details class='gm'>", "<details class='gm' open>", 1)
        days.setdefault(ui.day_text(t), []).append(row)
    hint = ui.hint("Tap a game for the spread, quarterbacks and each player's chance to score a "
                   "touchdown.")
    return hint + "".join(ui.day_list(d, rows) for d, rows in days.items())


def tiers(legs: list[dict], ranges, max_legs: int, intro: str) -> str:
    """legs: dicts with game, label, p, odds. Brute-force the likeliest parlays in each payout range."""
    combos = []
    for k in range(1, max_legs + 1):
        for c in combinations(legs, k):
            if len({l["game"] for l in c}) < k:
                continue
            d, p = 1.0, 1.0
            for l in c:
                d, p = d * dec(l["odds"]), p * l["p"]
            combos.append((c, d, p))
    cols = []
    for name, lo, hi in ranges:
        best = sorted([x for x in combos if lo <= x[1] < hi], key=lambda x: (-x[2], -x[1]))[:3]
        cards = [ui.parlay_card(name if j == 0 else f"Option {j + 1}", None,
                                [{"label": l["label"], "p": l["p"], "odds": l["odds"].replace("-", "−")} for l in c],
                                us(d), f"{ui.stake_text(STAKE)} wins", ui.money(STAKE * (d - 1)), p,
                                f"Pays {us(lo)} to {us(hi)}. All legs at DraftKings." if j == 0 else "All legs at DraftKings.")
                 for j, (c, d, p) in enumerate(best)]
        more = ui.more_options(f"{len(cards) - 1} more {name.lower()} options", cards[1:]) if len(cards) > 1 else ""
        cols.append(f"<div>{cards[0] if cards else ui.empty_card(name, 'Nothing in this range.')}{more}</div>")
    return ui.hint(intro) + f"<div class='cols'>{''.join(cols)}</div>"


def ml_parlays() -> str:
    legs = []
    for i, (t, a, h, ph, *_) in enumerate(SLATE):
        fav, p = (h, ph) if ph >= .5 else (a, 1 - ph)
        legs.append({"game": i, "label": f"{NAMES[fav]} to win", "p": p, "odds": american(p)})
    legs = sorted(legs, key=lambda l: -l["p"])[:12]
    return tiers(legs, [("Safer", 2.0, 3.0), ("Balanced", 3.0, 6.0), ("Long Shot", 6.0, 16.0)], 6,
                 "One parlay for each risk level, all legs at one sportsbook, one team per game. Each is the parlay "
                 "most likely to hit in its payout range. Every parlay pays at least even money.")


def td_parlays() -> str:
    legs = [{"game": g, "label": f"{n} to score", "p": p, "odds": o} for g, tm, n, p, o in PLAYERS if dec(o) <= 8]
    legs = sorted(legs, key=lambda l: -l["p"])[:14]
    return tiers(legs, [("Safer", 3.0, 7.0), ("Balanced", 7.0, 16.0), ("Long Shot", 16.0, 51.0)], 4,
                 "One parlay for each risk level, all legs at one sportsbook, one player per game. Each is the parlay "
                 "most likely to hit in its payout range. Players priced over +700 are left out.")


def main():
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name, tab, body in (("ui_preview.html", 0, matchups()), ("ui_preview_ml.html", 1, ml_parlays()),
                            ("ui_preview_td.html", 2, td_parlays())):
        (out / name).write_text(page(tab, body))
        print(f"saved {out / name}")


if __name__ == "__main__":
    main()
