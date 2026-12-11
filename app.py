"""NFL Week: every matchup with each team's chance to win and what a bet pays, touchdown
chances for every player, and moneyline and touchdown parlays at three risk levels (each
parlay at one sportsbook, never paying less than even money).

    pip install -r requirements-app.txt
    streamlit run app.py

Chances to win come from your model blended with the Vegas line by default (the most accurate in
tests); your model alone and the betting market are the other two choices in the sidebar. Odds come
from the sidebar buttons or from snapshots/ (saved by the scheduled GitHub job, kept across restarts).

Optional settings (.streamlit/secrets.toml or environment variables):
    ODDS_API_KEY   = "..."   # The Odds API key (free plan: 500 credits/month)
    ADMIN_PASSWORD = "..."   # if set, only someone with the password can refresh odds (public sites)
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import sys

import numpy as np
import pandas as pd
import streamlit as st

# Streamlit Cloud can swap in new files without restarting Python, leaving old copies of this project's modules in
# memory. When app.py has changed since they were loaded, drop them so the imports below load the new versions.
_APP_STAMP = os.path.getmtime(__file__)
if getattr(sys, "_nflpred_app_stamp", None) != _APP_STAMP:
    for _name in [n for n in sys.modules if n == "nflpred" or n.startswith("nflpred.")]:
        del sys.modules[_name]
    sys._nflpred_app_stamp = _APP_STAMP

from nflpred import config, edges, track, ui
from nflpred.data import load_games
from nflpred.kalshi import live_td
from nflpred.odds import fetch_odds
from nflpred.props import fetch_event_props, fetch_events, save_snapshot
from nflpred.scores import realistic_scores, team_score_pmf
from nflpred.suggest import (RISK_TIERS, SOURCES, TEAM_NAME, american, apply_td_model, market_view, ml_book_prices, ml_legs, ml_prices,
                             risk_parlays, td_book_prices, td_table)
from nflpred.injuries import long_term_out, out_ids, qb_changes, refresh_now, sleeper_players, week_status
from nflpred.teams import franchise
from nflpred.weekly import elo_params, next_week, weekly_picks

st.set_page_config(page_title="NFL Week", page_icon="🏈", layout="wide")
SNAP_DIR = config.DATA_DIR / "odds"                    # odds fetched with the sidebar buttons (lost on restart)
SHARED_DIR = config.ROOT / "snapshots"                  # odds saved by the scheduled GitHub job (kept in the repo)
STAMP_RE = re.compile(r"_(\d{8})_(\d{4})\.")
BOOK_NAMES = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
              "espnbet": "ESPN BET", "betrivers": "BetRivers", "fanatics": "Fanatics", "ballybet": "Bally Bet",
              "hardrockbet": "Hard Rock", "betonlineag": "BetOnline", "bovada": "Bovada", "pinnacle": "Pinnacle",
              "lowvig": "LowVig", "mybookieag": "MyBookie", "betus": "BetUS", "kalshi": "Kalshi"}
DISAGREE = 0.08

st.markdown(ui.CSS, unsafe_allow_html=True)


esc, money = ui.esc, ui.money


def book(k) -> str:
    return BOOK_NAMES.get(k, str(k))


def secret(name: str):
    paths = [Path.home() / ".streamlit/secrets.toml", Path.cwd() / ".streamlit/secrets.toml",
             Path(__file__).resolve().parent / ".streamlit/secrets.toml"]
    if any(p.exists() for p in paths):       # touching st.secrets without a file prints a warning
        try:
            return st.secrets[name]
        except Exception:
            pass
    return os.environ.get(name)


def saved_at(p: Path) -> datetime:
    """When a snapshot was taken: from its name (UTC) for the shared ones, whose file times are checkout
    times, else the file's own time."""
    m = STAMP_RE.search(p.name)
    if p.parent == SHARED_DIR and m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M").replace(tzinfo=ZoneInfo("UTC"))
    return datetime.fromtimestamp(p.stat().st_mtime, ZoneInfo("UTC"))


def latest(pattern: str) -> Path | None:
    """Newest snapshot matching pattern (plain or .gz) from the sidebar buttons or the scheduled job."""
    files = [f for d in (SNAP_DIR, SHARED_DIR) if d.exists() for pat in (pattern, pattern + ".gz") for f in d.glob(pat)]
    return max(files, key=saved_at) if files else None


def stamp(p: Path | None) -> str:
    if not p:
        return "Not loaded yet"
    t = saved_at(p).astimezone(ZoneInfo("America/New_York"))     # the server runs on UTC
    return f"{t:%a}, {t:%b} {t.day} at {ui.clock(t)} ET"


@st.cache_data(ttl=6 * 3600, show_spinner="Loading this week's games...")
def get_games():
    path = os.environ.get("NFLPRED_GAMES")
    return load_games(path, refresh=path is None)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_coaches():
    """Raw nflverse schedule with head coaches, results and closing spreads (for the coach fade)."""
    path = os.environ.get("NFLPRED_GAMES") or str(config.DATA_DIR / "games.csv")
    try:
        return pd.read_csv(path, usecols=["season", "week", "game_type", "home_team", "away_team", "home_coach",
                                          "away_coach", "result", "spread_line"])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=6 * 3600, show_spinner="Running the model (about a minute the first time)...")
def get_picks(season: int, week: int, qb_overrides: tuple = ()):
    """qb_overrides: ((team, quarterback id), ...) for teams whose starter is ruled out."""
    games = get_games()
    return weekly_picks(games, season, week, qb_overrides=dict(qb_overrides) or None, params=elo_params(games))[0]


@st.cache_data(show_spinner=False)
def get_pmf():
    return team_score_pmf(get_games())


@st.cache_data(ttl=24 * 3600, show_spinner="Loading team rosters...")
def get_roster(season: int):
    path = os.environ.get("NFLPRED_ROSTER")
    if path:
        return pd.read_csv(path)
    try:
        from nflpred.td_model import load_roster
        return load_roster(season, max_age_hours=12)
    except Exception:
        return None


@st.cache_data(ttl=12 * 3600, show_spinner="Running your touchdown model (a few minutes the first time)...")
def get_td_model(season: int, week: int, own_lines: tuple | None, outs: tuple = ()):
    """Your touchdown model's chance to score for every player in the next games. own_lines:
    (game_id, home margin, total) from your game model, used in place of the Vegas line."""
    from nflpred.td_model import load_opportunities, upcoming_probs
    games = get_games().copy()
    if own_lines:
        ol = pd.DataFrame(own_lines, columns=["game_id", "m", "t"]).set_index("game_id")
        up = games["game_id"].isin(ol.index) & ~games["played"]
        games.loc[up, "spread_line"] = games.loc[up, "game_id"].map(ol["m"]).values
        games.loc[up, "total_line"] = games.loc[up, "game_id"].map(ol["t"]).values
    opps = pd.concat([load_opportunities(range(season - 2, season)),
                      load_opportunities([season], refresh=True)], ignore_index=True)
    roster = get_roster(season)
    if roster is None or not len(roster):
        return pd.DataFrame()
    return upcoming_probs(games, opps, roster, out_ids=set(outs))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_sleeper() -> pd.DataFrame:
    path = os.environ.get("NFLPRED_SLEEPER")
    try:
        return sleeper_players(12.0, Path(path) if path else None)
    except Exception:  # pragma: no cover - network
        return pd.DataFrame()


@st.cache_data(ttl=2 * 3600, show_spinner=False)
def get_injuries(season: int, week: int) -> pd.DataFrame:
    try:
        return week_status(season, week)
    except Exception:  # pragma: no cover - network
        return pd.DataFrame(columns=["team_fr", "gsis_id", "full_name", "position", "status"])


@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float):
    if path.endswith(".gz"):
        import gzip
        return json.loads(gzip.decompress(Path(path).read_bytes()).decode())
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float):
    return pd.read_csv(path)


# ----------------------------------------------------------------------------- sidebar

ADMIN, API_KEY = secret("ADMIN_PASSWORD"), secret("ODDS_API_KEY")
lines_path, props_path = latest("odds_*.json"), latest("props_*.json")
lines = read_json(str(lines_path), lines_path.stat().st_mtime) if lines_path else []
props = read_json(str(props_path), props_path.stat().st_mtime) if props_path else []
kalshi_path = latest("kalshi_live_*.csv")
kalshi = read_csv(str(kalshi_path), kalshi_path.stat().st_mtime) if kalshi_path else pd.DataFrame()

with st.sidebar:
    st.header("Settings")
    stake = st.number_input("Bet size (units)", min_value=0.1, max_value=100.0, value=1.0, step=0.5,
                            help="A unit is whatever you usually bet. Payouts are shown in units.")
    bankroll = st.number_input("Bankroll (units)", min_value=1.0, max_value=100000.0, value=100.0, step=10.0,
                               help="What you've set aside for betting this season, in units. Suggested stakes are a "
                                    "quarter of the Kelly amount (a tenth for experimental bets), never more than 3% "
                                    "of your bankroll on one bet.")
    boost = st.number_input("Profit boost you have (%)", min_value=0, max_value=200, value=0, step=5,
                            help="The profit boost from your sportsbook app, if you have one. Each parlay shows "
                                 "whether it's worth it with your boost; Best value ranks parlays by it.") / 100
    boost_legs = st.number_input("Boost needs at least (legs)", min_value=1, max_value=8, value=1, step=1,
                                 help="Many boosts only count on parlays with enough legs, e.g. FanDuel's "
                                      "30% boost on 3+ leg parlays.") if boost > 0 else 1
    seen = sorted({b["key"] for ev in lines + props for b in ev.get("bookmakers", [])} |
                  ({"kalshi"} if len(kalshi) else set()))
    choices = seen or ["draftkings", "fanduel", "betmgm", "williamhill_us", "espnbet"]
    default = [b for b in ("draftkings", "fanduel") if b in choices] or choices[:2]
    books = st.multiselect("Your sportsbooks", choices, default=default, format_func=book)
    source = st.radio("Win chances from", list(SOURCES), format_func=SOURCES.get, index=list(SOURCES).index("blend"),
                      help="Your model + Vegas line (default): your stats blended with the betting line; it tested most "
                           "accurate and its parlays lost the least. Your model: your stats only, no betting lines. "
                           "Vegas: the betting market's own chances (needs game odds loaded).")
    st.subheader("Prices")
    st.markdown(f"<div class='side-meta'>Game odds: <b>{stamp(lines_path)}</b><br>"
                f"Touchdown odds: <b>{stamp(props_path)}</b><br>"
                f"Kalshi touchdown prices: <b>{stamp(kalshi_path)}</b></div>", unsafe_allow_html=True)
    if st.button("Update Kalshi touchdown prices (free)", use_container_width=True, type="primary"):
        with st.spinner("Getting Kalshi touchdown prices..."):
            try:
                live_td(get_games())
            except Exception as e:
                st.error(f"Kalshi didn't respond ({e}). Try again in a minute.")
        st.rerun()
    key = API_KEY or (None if ADMIN else st.text_input("Odds API key", type="password"))
    can_refresh = bool(key) and (not ADMIN or st.text_input("Admin password", type="password") == ADMIN)
    if st.button("Update game odds (6 credits)", disabled=not can_refresh, use_container_width=True):
        with st.spinner("Getting game odds..."):
            fetch_odds(key, "us,eu", "h2h,spreads,totals")
        st.rerun()
    if st.button("Update sportsbook touchdown odds (about 1 credit per game)", disabled=not can_refresh,
                 use_container_width=True):
        with st.spinner("Getting touchdown odds..."):
            out = []
            for ev in fetch_events(key, 7):
                try:
                    out.append(fetch_event_props(key, ev["id"])[0])
                except Exception:
                    pass
            save_snapshot(out)
        st.rerun()
    if not key:
        st.caption("Game odds and sportsbook touchdown odds need a free Odds API key. Kalshi prices don't.")

# ----------------------------------------------------------------------------- data

games = get_games()
nw = next_week(games)
if nw is None:
    st.markdown(ui.header(0, "", "") .replace("Week 0", "NFL"), unsafe_allow_html=True)
    st.markdown(ui.notice("No upcoming games in the schedule yet."), unsafe_allow_html=True)
    st.stop()
season, week = nw
# who's playing: this week's official injury report, injured reserve and depth charts
inj = get_injuries(season, week)
sleeper = get_sleeper()
roster = get_roster(season)
unavailable = out_ids(inj) | long_term_out(sleeper, roster)
try:
    qb_swaps = qb_changes(games, season, week, unavailable, inj, sleeper, roster)
except Exception:  # pragma: no cover - never let this block the page
    qb_swaps = {}
with st.sidebar:
    st.subheader("Who's playing")
    inj_path = config.DATA_DIR / f"injuries_{season}.csv"
    sl_path = Path(os.environ.get("NFLPRED_SLEEPER") or config.DATA_DIR / "sleeper_players.json")
    st.markdown(f"<div class='side-meta'>Injury report: <b>{stamp(inj_path if inj_path.exists() else None)}</b><br>"
                f"Injured reserve and depth charts: <b>{stamp(sl_path if sl_path.exists() and len(sleeper) else None)}</b><br>"
                f"Ruled out this week: <b>{len(out_ids(inj))}</b><br>"
                f"On injured reserve, PUP or suspended: <b>{len(long_term_out(sleeper, roster, {'RES'}))}</b></div>",
                unsafe_allow_html=True)
    st.caption("Both refresh on their own every few hours. Players ruled Out or Doubtful, or on injured "
               "reserve, are left out of the touchdown model; a ruled-out starting quarterback is replaced "
               "by his backup in the game model. Inactives are announced about 90 minutes before kickoff: "
               "check Questionable players then.")
    if st.button("Update injury report (free)", use_container_width=True):
        with st.spinner("Getting the latest injury report..."):
            refresh_now(season)
            get_injuries.clear()
            get_sleeper.clear()
        st.rerun()
picks = get_picks(season, week, tuple(sorted((t, c["new_id"]) for t, c in qb_swaps.items())))
picks = picks.sort_values("kickoff").reset_index(drop=True)
now_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None)     # schedule times are Eastern
started = {f"{r.away}@{r.home}" for r in picks.itertuples() if r.kickoff <= now_et}
open_games = {f"{r.away}@{r.home}" for r in picks.itertuples()} - started    # this week's games you can still bet
market = market_view(lines) if lines else pd.DataFrame()
prices = ml_prices(lines, books) if lines else pd.DataFrame(columns=["home", "away", "side", "price", "book"])
legs_ml = ml_legs(picks, prices, market, source).assign(kind="ML")
td = td_table(props, books, roster, kalshi) if props or len(kalshi) else pd.DataFrame()
td_note = ""
if source != "market":
    try:
        own = (tuple(zip(picks["game_id"], picks["stats_margin"], picks["stats_total"]))
               if source == "model" and "stats_total" in picks else None)
        td = apply_td_model(td, get_td_model(season, week, own, tuple(sorted(unavailable))), picks)
        q = inj[inj["status"].isin(["Questionable", "Missed practice"])].set_index("gsis_id")["status"]
        td["tag"] = td["player_id"].astype(str).map(q).fillna("")
    except Exception as e:  # pragma: no cover - data download problems on the server
        td_note = f"Your touchdown model couldn't run right now ({type(e).__name__}), so market chances are shown."
legs_td = td.assign(kind="TD") if len(td) else pd.DataFrame()
# fair chances: the sharpest no-vig moneyline (Pinnacle first) and Kalshi's touchdown price
legs_ml["p_fair"] = legs_ml["p_market"]
if len(legs_td):
    legs_td["p_fair"] = legs_td["p_kalshi"] if "p_kalshi" in legs_td else np.nan
if len(market):
    picks = picks.merge(market, on=["home", "away"], how="left")
else:
    picks["live_spread"] = picks["live_total"] = picks["p_home_mkt"] = np.nan


def team_name(a: str) -> str:
    return TEAM_NAME.get(a, a)


def last_name(a: str) -> str:
    return team_name(a).split()[-1]


def wins_html(price) -> str:
    return f"{ui.stake_text(stake)} wins <b>{money(stake * (price - 1))}</b>" if pd.notna(price) else ""


def odds(price, bk) -> str:
    return ui.odds_text(american(price), book(bk)) if pd.notna(price) else ""


def score_text(home: str, away: str, h: int, a: int) -> str:
    return f"{home} {h}, {away} {a}" if h >= a else f"{away} {a}, {home} {h}"


def line_text(home: str, away: str, margin: float) -> str:
    m = round(margin * 2) / 2
    return "Even" if m == 0 else f"{home if m > 0 else away} −{abs(m):g}"


def model_view(g):
    """Your model's own score, line and total (stats only), or None if it isn't available."""
    if source != "model" or not hasattr(g, "stats_home_pts") or pd.isna(g.stats_home_pts):
        return None
    h, a = int(g.stats_home_pts), int(g.stats_away_pts)
    return score_text(g.home, g.away, h, a), line_text(g.home, g.away, g.stats_margin), f"{g.stats_total:g}"


def vegas_line(g) -> str:
    sp = g.live_spread if pd.notna(g.live_spread) else g.mkt_spread
    return "" if pd.isna(sp) else line_text(g.home, g.away, sp)


def projected(g) -> tuple[str, str, str]:
    mv = model_view(g)
    if mv:
        return mv
    sp = g.live_spread if pd.notna(g.live_spread) else g.mkt_spread
    tot = g.live_total if pd.notna(g.live_total) else g.mkt_total
    if pd.isna(sp) or pd.isna(tot):
        return g.score, "", ""
    h, a = realistic_scores([(tot + sp) / 2], [(tot - sp) / 2], get_pmf())
    h, a = int(h[0]), int(a[0])
    score = f"{g.home} {h}, {g.away} {a}" if h >= a else f"{g.away} {a}, {g.home} {h}"
    fav = g.home if sp > 0 else g.away
    return score, (f"{fav} −{abs(sp):g}" if sp else "Even"), f"{tot:g}"


def td_html(team_title: str, df: pd.DataFrame) -> str:
    rows = [{"player": r["player"], "p": r["p_win"], "odds": odds(r["price"], r["book"]), "pay": wins_html(r["price"]),
             "tag": r.get("tag") or ""}
            for r in df.sort_values("p_win", ascending=False).to_dict("records")]
    return ui.td_rows(team_title, rows)


def game_tds(g) -> str:
    if not len(td):
        return ui.td_columns([], "Touchdown chances show up after you update Kalshi touchdown prices in the sidebar."
                                 if source == "market" else "Your touchdown model has no players for this week yet.")
    tg = td[td["game"] == f"{g.away}@{g.home}"]
    if not len(tg):
        return ui.td_columns([], "No touchdown prices for this game yet." if source == "market"
                                 else "Your touchdown model has no players for this game yet.")
    blocks = [td_html(team_name(t), tg[tg["team"] == t]) for t in (g.away, g.home)]
    if tg["team"].isna().any():
        blocks.append(td_html("Other players", tg[tg["team"].isna()]))
    return ui.td_columns(blocks)


def matchup_row(g) -> str:
    legs_g = legs_ml[legs_ml["game"] == f"{g.away}@{g.home}"].set_index("side")
    vals = {}
    for side in ("away", "home"):
        leg = legs_g.loc[side] if side in legs_g.index else None
        p = float(leg["p_win"]) if leg is not None else float(getattr(g, f"{side}_win_prob"))
        price = leg["price"] if leg is not None else np.nan
        vals[side] = (p, odds(price, leg["book"]) if pd.notna(price) else "", wins_html(price))
    score, spread, total = projected(g)
    status = ""
    if g.kickoff <= now_et:                       # can't bet it any more: no odds or payouts
        status = "Played" if now_et - g.kickoff > pd.Timedelta(hours=4, minutes=30) else "Under way"
        vals = {s: (v[0], "", "") for s, v in vals.items()}
    swaps = [qb_swaps[franchise(t)] for t in (g.away, g.home) if franchise(t) in qb_swaps]
    named = [qb_swaps[franchise(t)]["new_name"] if franchise(t) in qb_swaps else q
             for t, q in ((g.away, g.away_qb), (g.home, g.home_qb))]
    named = [q for q in named if isinstance(q, str) and not re.match(r"^\d{2}-\d+$", q)]
    gi = inj[inj["team_fr"].isin([franchise(g.away), franchise(g.home)])] if len(inj) else inj
    rep_html = ui.injury_report([(team_name(t), [(r.status, r.full_name, r.position) for r in
                                                gi[gi["team_fr"] == franchise(t)].itertuples()]) for t in (g.away, g.home)])
    qb_out = [q for q in named if len(gi) and
              ((gi["full_name"].astype(str).str.lower() == q.lower()) & gi["status"].isin(["Out", "Doubtful"])).any()]
    flag, tag = "", "Model differs"
    p_mine = vals["home"][0]
    if source == "market":
        if pd.notna(g.p_home_mkt) and abs(g.home_win_prob - g.p_home_mkt) >= DISAGREE:
            flag = (f"Your model has the {last_name(g.home)} at {g.home_win_prob:.0%}, the market "
                    f"{g.p_home_mkt:.0%}. A gap this size usually means quarterback or injury news the model "
                    f"hasn't seen yet.")
    elif pd.notna(g.p_home_mkt) and abs(p_mine - g.p_home_mkt) >= DISAGREE:
        tag = "Vegas differs"
        flag = (f"Your model has the {last_name(g.home)} at {p_mine:.0%}; Vegas has them at {g.p_home_mkt:.0%}. "
                f"Check for quarterback or injury news before betting on the difference.")
    if swaps:
        tag = "QB change"
        flag = (" ".join(f"{c['out_name']} is ruled out, so your model has {c['new_name']} starting." for c in swaps)
                + " Win chances and scores are based on that. " + flag).strip()
    if qb_out:
        tag = "QB on injury report"
        flag = (f"{' and '.join(qb_out)} {'is' if len(qb_out) == 1 else 'are'} listed Out or Doubtful and no "
                f"backup could be named, so the numbers assume he plays. Check who starts before betting this "
                f"game. " + flag).strip()
    facts = None
    if source == "model":
        facts = [("Your line", spread), ("Vegas line", vegas_line(g)), ("Your total", total)]
    return ui.matchup_row(kickoff=g.kickoff, away_name=team_name(g.away), home_name=team_name(g.home),
                          p_away=vals["away"][0], p_home=vals["home"][0], away_odds=vals["away"][1],
                          home_odds=vals["home"][1], away_pay=vals["away"][2], home_pay=vals["home"][2],
                          projected=score, spread=spread, total=total,
                          qbs=" and ".join(named) if len(named) == 2 else "", flag=flag, tds=game_tds(g),
                          facts=facts, flag_tag=tag, injuries=rep_html, status=status)


def parlay_html(title: str, r: dict, sub: str, record: str = "", mode: str = "likely") -> str:
    legs = [{"label": l["label"] + (f" ({l['tag']})" if isinstance(l.get("tag"), str) and l.get("tag") else ""),
             "p": l["p_win"], "odds": american(l["price"]).replace("-", "−")}
            for l in r["legs_df"].to_dict("records")]
    return ui.parlay_card(title, None, legs, american(r["price"]).replace("-", "−"),
                          f"{ui.stake_text(stake)} wins", money(stake * (r["price"] - 1)), r["p_all_win"], sub,
                          foot=boost_foot(r) + stake_foot(r, mode) + (ui.record_line(record) if record else ""))


def stake_foot(r: dict, mode: str) -> str:
    """Best value cards: expected value and the suggested stake for your bankroll."""
    if mode != "value":
        return ""
    ev = r.get("ev_boosted", np.nan)
    if not np.isfinite(ev) or ev <= 0 or (boost > 0 and r["legs"] < boost_legs):
        return ""
    price = 1 + (r["price"] - 1) * (1 + boost)
    units = edges.kelly_stake(ev, price, bankroll, "math" if boost > 0 else "price")
    return ui.boost_line(f"Expected value {signed(ev * 100, 0)}% per bet.",
                         f"Bet {units:g}u ({edges.TIERS['math' if boost > 0 else 'price'][0].lower()}).")


def signed(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def record_text(kind: str, tier: str, mode: str) -> str:
    """How this risk level did in the 2010-2026 test, for the mode on screen (moneyline parlays only)."""
    if kind != "ML":
        return ""
    span = f"{track.FIRST}–{track.LAST}"
    if mode == "value":
        per, up, exp, worst = track.BOOST30[tier]
        return (f"Tested {span} with a 30% boost, one a week: {signed(per)}u a season, up in {up} of "
                f"{track.SEASONS} seasons; the odds predicted about {signed(exp)}u. Worst season {signed(worst, 0)}u.")
    per, up = track.NO_BOOST[source][tier]
    result = "about break-even" if abs(per) < 0.05 else f"{signed(per)}u a season"
    return f"Tested {span}, one a week, no boost: {result}, up in {up} of {track.SEASONS} seasons."


def boost_foot(r: dict) -> str:
    """What profit boost this parlay needs to be worth it at fair chances, and what yours does."""
    need = r.get("boost_needed", np.nan)
    if not np.isfinite(need):
        return ""
    about = "" if r.get("fair_complete") else "about "
    if need <= 0:
        return ui.boost_line(f"Worth it without a boost: {about}{-need:.0%} more payout than fair.")
    if need < 0.01:
        text = "Needs less than a 1% boost to be worth it."
    else:
        pct = f"{need:.0%}"
        art = "an" if pct.startswith(("8", "11", "18")) else "a"
        text = f"Needs {'about ' if about else ''}{art} {pct} boost to be worth it."
    if boost <= 0:
        return ui.boost_line(text)
    if r["legs"] < boost_legs:
        return ui.boost_line(text, f"Your boost needs {boost_legs}+ legs; this has {r['legs']}.", good=False)
    if boost >= need:
        won = stake * (r["price"] - 1) * (1 + boost)
        return ui.boost_line(text, f"With your {boost:.0%} boost: worth it, {ui.stake_text(stake)} wins {money(won)}.")
    return ui.boost_line(text, f"Your {boost:.0%} boost isn't enough.", good=False)


def risk_columns(kind: str, legs: pd.DataFrame, book_prices: pd.DataFrame, keys: list[str], mode: str = "likely", **kw):
    """Three parlays, one per risk level, each at a single sportsbook; two alternates under each."""
    tiers = RISK_TIERS[kind]
    res = risk_parlays(legs, book_prices, keys, tiers, objective=mode, boost=boost,
                       min_legs=boost_legs if mode == "value" else 2, **kw)
    cols = st.columns(3, gap="medium")
    for col, (name, lo, hi) in zip(cols, tiers):
        with col:
            rs = res[name]
            if not rs:
                msg = (f"No {name.lower()} parlay beats the fair price at your sportsbooks right now"
                       + (f", even with your {boost:.0%} boost." if boost > 0 else ". A profit boost can change that.")
                       if mode == "value" else
                       f"Nothing pays {american(lo)} to {american(hi)} at your sportsbooks right now. Add another "
                       f"sportsbook or update odds.")
                st.markdown(ui.empty_card(name, msg), unsafe_allow_html=True)
                continue
            top = rs[0]
            more = [parlay_html(f"Option {i}", r, f"All legs at {book(r['book'])}.", mode=mode) for i, r in enumerate(rs[1:], 2)]
            st.markdown(parlay_html(name, top, f"Pays {american(lo)} to {american(hi)}. All legs at "
                                               f"{book(top['book'])}.", record_text(kind, name, mode), mode)
                        + ui.more_options(f"{len(more)} more {name.lower()} option{'s' if len(more) > 1 else ''}", more),
                        unsafe_allow_html=True)


def weekly_bets():
    """Every bet this week with positive expected value, ranked by expected profit, with suggested stakes."""
    rows = []
    def add(label, detail, ev, price, tier):
        units = edges.kelly_stake(ev, price, bankroll, tier)
        if units > 0:
            rows.append(dict(label=label, detail=detail, ev=ev, units=units, tier=edges.TIERS[tier][0],
                             exp=units * ev))
    if lines:
        wl = edges.wong_legs(lines)
        wl = wl[wl["game"].isin(open_games)] if len(wl) else wl
        if len(wl) >= 2:
            two = wl.head(2)
            add("Underdog +6 parlay: " + " and ".join(two["label"].str.replace(r" \(from .*\)", "", regex=True)),
                "2 teams, 6 points, at −120 (DraftKings' usual price; check it)",
                float(np.prod(two["chance"])) * edges.TEASER_PRICE - 1, edges.TEASER_PRICE, "proven")
        if boost > 0:
            bp = ml_book_prices(lines, parlay_books)
            if not bp.empty:
                res = risk_parlays(for_mode(legs_ml, "value"), bp, ["home", "away", "side"], RISK_TIERS["ML"],
                                   objective="value", boost=boost, min_legs=boost_legs, max_legs=6, pool_size=18)
                cands = []
                for name, rs in res.items():
                    if rs and rs[0]["ev_boosted"] > 0 and rs[0]["legs"] >= boost_legs:
                        r = rs[0]
                        price = 1 + (r["price"] - 1) * (1 + boost)
                        p = r["p_fair_all"]
                        cands.append((r["ev_boosted"] / (np.sqrt(p * (1 - p)) * price), name, r, price))
                if cands:
                    _, name, r, price = max(cands, key=lambda c: c[0])
                    add(f"Boosted {name} parlay: " + ", ".join(r["legs_df"]["label"]),
                        f"{american(r['price']).replace('-', '−')} at {book(r['book'])}, {american(price).replace('-', '−')} with your {boost:.0%} boost "
                        f"(the best return for its risk of the three)", r["ev_boosted"], price, "math")
        v = edges.ml_value(lines, parlay_books, min_ev=0.02)
        for r in v[v["game"].isin(open_games)].drop_duplicates("label").head(3).itertuples():
            add(r.label, f"{american(r.price).replace('-', '−')} at {book(r.book)}; fair chance {r.p_fair:.0%}", r.ev, r.price, "price")
        cf = edges.coach_fade(get_coaches(), coach_games())
        for r in cf[cf["game"].isin(open_games)].itertuples() if len(cf) else []:
            sp = edges.best_spread(lines, parlay_books, r.home, r.away, r.side)
            if sp:
                add(f"{TEAM_NAME.get(r.team, r.team)} {sp['point']:+g}".replace("-", "−"),
                    f"{american(sp['price']).replace('-', '−')} at {book(sp['book'])}. Coach fade: {r.dominant} beat the spread by "
                    f"{r.margin:.1f} pts a game in {r.meetings} meetings with {r.coach}; the other side covered 56% "
                    f"in 2002–2026 tests", edges.COACH_FADE_COVER * sp["price"] - 1, sp["price"], "experimental")
    if props and len(kalshi):
        tv = edges.td_value(props, kalshi, parlay_books, min_ev=0.05)
        for r in tv[tv["game"].isin(open_games)].drop_duplicates("label").head(3).itertuples():
            add(r.label, f"{american(r.price).replace('-', '−')} at {book(r.book)}; Kalshi chance {r.p_fair:.0%}", r.ev, r.price, "price")
    rows.sort(key=lambda r: -r["exp"])
    staked, expected = sum(r["units"] for r in rows), sum(r["exp"] for r in rows)
    summary = (f"Suggested stakes on a {bankroll:g}u bankroll: {staked:g}u in all, expected profit about "
               f"{signed(expected, 2)}u. Expected value is per bet; most of these lose on any given week.") if rows else ""
    empty = ("Nothing worth betting yet: game odds aren't loaded." if not lines else
             "No bet this week pays more than its fair chance at your sportsbooks. Enter a profit boost if you have "
             "one, and check again after odds update.")
    st.markdown(ui.bets_list("This week's bets", rows, summary, empty), unsafe_allow_html=True)


def coach_games() -> pd.DataFrame:
    """This week's games with each side's head coach (from the raw schedule)."""
    raw = get_coaches()
    if raw.empty:
        return raw
    return raw[(raw["season"] == season) & (raw["week"] == week) & raw["result"].isna()]


def hint(text: str):
    st.markdown(ui.hint(text), unsafe_allow_html=True)


def notice(html_text: str):
    st.markdown(ui.notice(html_text), unsafe_allow_html=True)


MODES = {"likely": "Most likely to hit (for fun)", "value": "Best value"}
VALUE_HINT = ("Best value: the parlays with the biggest expected payout at fair chances ({fair}), with your profit "
              "boost counted. Without a boost every leg must pay more than its fair chance, so some weeks nothing "
              "qualifies. Prices are from {when}: bet only at the price shown or better.")


def for_mode(legs: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Legs of games you can still bet. In Best value the chances shown are the fair ones the
    parlays are chosen by (Pinnacle / Kalshi), so legs without a fair chance drop out."""
    legs = legs[legs["game"].isin(open_games)]
    if mode == "value":
        legs = legs.dropna(subset=["p_fair"]).assign(p_win=lambda x: x["p_fair"])
    return legs


# ----------------------------------------------------------------------------- page

note = {"model": "Win chances and scores come from your model (your stats, no betting lines)",
        "blend": "Win chances come from your model blended with the Vegas line",
        "market": "Win chances come from the betting market" if len(market) else
                  "Win chances come from your model until game odds are loaded"}[source] + \
       (", touchdown chances from your touchdown model." if source != "market" and not td_note else
        ", touchdown chances from Kalshi." if len(kalshi) else ".") + \
       " Payouts are in units (your bet size) at the best price at your sportsbooks."
st.markdown(ui.header(week, ui.date_range(picks["kickoff"].min(), picks["kickoff"].max()), note),
            unsafe_allow_html=True)
if td_note:
    notice(td_note)
parlay_books = [b for b in books if b != "kalshi"] or None
weekly_bets()
tabs = st.tabs(["Matchups", "ML Parlays", "TD Parlays"])

with tabs[0]:
    hint("Tap a game for the spread, quarterbacks and each player's chance to score a touchdown.")
    days = picks.groupby(picks["kickoff"].dt.date, sort=True)
    st.markdown("".join(ui.day_list(ui.day_text(gd["kickoff"].iloc[0]), [matchup_row(g) for g in gd.itertuples()])
                        for _, gd in days), unsafe_allow_html=True)

def value_singles(v: pd.DataFrame, title: str) -> str:
    """Single bets whose price beats the fair chance (with your boost), best first."""
    if len(v):
        v = v[v["game"].isin(open_games)].copy()
        v["ev_b"] = v["p_fair"] * edges.boosted_price(v["price"], boost) - 1
        v = v[v["ev_b"] >= 0.01].sort_values("ev_b", ascending=False).drop_duplicates("label").head(8)
    rows = [{"label": r.label, "odds": f"{american(r.price).replace('-', '−')} at {esc(book(r.book))}",
             "fair": r.p_fair, "ev": r.ev_b,
             "pay": f"{ui.stake_text(stake)} wins <b>{money(stake * (float(edges.boosted_price(r.price, boost)) - 1))}</b>"}
            for r in v.itertuples()] if len(v) else []
    return ui.value_rows(title + (f" (with your {boost:.0%} boost)" if boost > 0 else ""), rows,
                         "None right now at your sportsbooks. Prices move all week; check again after updating odds.")


def teaser_block():
    legs = edges.wong_legs(lines)
    legs = legs[legs["game"].isin(open_games)] if len(legs) else legs
    st.markdown("<div class='section-h'>Underdog +6 parlay</div>", unsafe_allow_html=True)
    hint("Two underdogs, each given 6 extra points on the spread, in one bet that pays less than a normal parlay: at "
         "−120 you bet 1.2u to win 1u, and both teams must cover. The site only suggests underdogs of +1.5 to +2.5, because moving them "
         "to +7.5 to +8.5 crosses 3 and 7, the two most common NFL margins. From 2010 to 2026 legs like these "
         f"covered 77% of the time (79% in games with a total under 49); these two-team bets at −120 returned "
         f"+{track.TEASER[2]:.1%}, about {signed(track.TEASER[0])}u a season, up in {track.TEASER[1]} of "
         f"{track.SEASONS} seasons. It's the one edge here that needs no boost, but only at about −120: check the "
         "price first. A tie on a leg refunds the bet. Sportsbooks list it under Teasers: pick 6 points and the "
         "two teams.")
    if len(legs) < 2:
        notice("No underdog +6 parlay yet this week: it needs two underdogs of +1.5 to +2.5. Lines move through the week, "
               "so check again after updating game odds.")
        return
    two = legs.head(2)
    p_all = float(np.prod(two["chance"]))
    ev = p_all * edges.TEASER_PRICE - 1
    card = ui.parlay_card("Underdog +6 parlay", None, [{"label": r.label, "p": r.chance, "odds": ""} for r in two.itertuples()],
                          "−120", f"{ui.stake_text(stake)} wins", money(stake * (edges.TEASER_PRICE - 1)), p_all,
                          "2 teams, 6 points, at DraftKings.",
                          foot=ui.boost_line(f"Expected about +{ev:.0%} at −120, DraftKings' usual price for it; check "
                                             f"it in the app. At FanDuel's usual price (about −134) it's about "
                                             f"+{p_all * (1 + 100 / 134) - 1:.0%}."))
    extra = legs.iloc[2:]
    st.markdown(f"<div class='cols1'>{card}</div>", unsafe_allow_html=True)
    if len(extra):
        hint("Other qualifying underdogs this week: " + ", ".join(extra["label"]) + ".")


def boost_checker(kind: str, choices: pd.DataFrame):
    """Check a boosted bet you see in a sportsbook app against fair chances."""
    st.markdown("<div class='section-h'>Check a boost you see in the app</div>", unsafe_allow_html=True)
    hint("Pick the legs of the boosted bet and type its boosted odds. The site compares them with fair chances ("
         + ("Pinnacle's price with its cut removed" if kind == "ML" else "Kalshi's price") + ").")
    if choices.empty:
        notice("No fair prices loaded for this week yet. Update odds" + (" and Kalshi prices" if kind == "TD" else "")
               + " in the sidebar.")
        return
    c1, c2 = st.columns([3, 1])
    picked = c1.multiselect("Legs", choices["label"].tolist(), key=f"chk_{kind}")
    odds_text = c2.text_input("Boosted odds", "+110", key=f"chk_odds_{kind}")
    d = edges.american_to_decimal(odds_text)
    if not picked:
        return
    if not np.isfinite(d):
        notice("Type the boosted odds the way the app shows them, like +110 or −120.")
        return
    sel = choices[choices["label"].isin(picked)]
    same = sel["game"].duplicated().any()
    r = edges.check_boost(sel["p_fair"].tolist(), d)
    verdict = (f"Worth it: about +{r['ev']:.0%} expected" if r["ev"] > 0.005 else
               f"Not worth it: about {r['ev']:.0%} expected" if r["ev"] < -0.005 else "About break-even")
    lines = "".join(f"<li><span class='name'>{esc(l.label)}</span><small>fair chance {l.p_fair:.0%}</small></li>"
                    for l in sel.itertuples())
    note = (" Two legs are from the same game; same-game legs move together, so treat this as rough." if same else "")
    st.markdown(f"<article class='pc cols1'><div class='pc-head'><span class='pc-title'>{esc(verdict)}</span></div>"
                f"<ul class='pc-legs'>{lines}</ul><div class='pc-pay'><div><span>Boosted odds</span>"
                f"<b>{esc(american(d).replace('-', '−'))}</b></div><div><span>Fair odds</span>"
                f"<b>{esc(american(r['fair_price']).replace('-', '−'))}</b></div><div><span>Chance all hit</span>"
                f"<b>{r['p']:.0%}</b></div></div>"
                + (f"<div class='boost'>{esc(note.strip())}</div>" if note else "") + "</article>",
                unsafe_allow_html=True)


def track_block():
    """Season-by-season results of the site's moneyline parlays and the teaser in the 2010-2026 test."""
    st.markdown("<div class='section-h'>Track record</div>", unsafe_allow_html=True)
    hint(f"Units won or lost each season, {track.FIRST} to {track.LAST}, betting 1u at the closing moneylines, with "
         "every season predicted using only earlier seasons. \"No boost\" is the site's three parlays a week, one "
         "per risk level, picked from the source in the sidebar. Each boosted column is one Best value parlay of 3+ "
         "legs a week with a 30% profit boost; you can boost only one parlay a week, so pick one level. \"Underdog +6 parlay\" is "
         "one two-underdog +6 parlay a week. Boosted results ran "
         f"ahead of what the odds predicted (about {signed(track.BOOST30['Safer'][2])}u, "
         f"{signed(track.BOOST30['Balanced'][2])}u and {signed(track.BOOST30['Long Shot'][2])}u a season for "
         f"Safer, Balanced and Long Shot), so expect less. "
         f"{track.LAST} is a partial season.")
    t = track.table()
    cols = [(f"nb_{source}", f"No boost ({SOURCES[source]})"), ("boost_safer", "Safer, boosted"),
            ("boost_bal", "Balanced, boosted"), ("boost_long", "Long Shot, boosted"), ("teaser", "Underdog +6 parlay")]
    st.markdown(ui.track_table(t, cols, track.SEASONS), unsafe_allow_html=True)


def promo_block():
    st.markdown("<div class='section-h'>Turn a bonus bet or boost into money you keep</div>", unsafe_allow_html=True)
    hint("Bet the promo on one team and cash on the other team at another sportsbook, sized so you get the same "
         "amount back whichever team wins.")
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.2, 1])
    kind = c1.radio("Promo", ["Bonus bet", "Profit boost"], horizontal=True, key="promo_kind")
    amount = c2.number_input("Amount (units)", min_value=0.5, max_value=500.0, value=5.0, step=0.5, key="promo_amt")
    promo_books = [b for b in parlay_books or [] if b != "kalshi"] or ["draftkings", "fanduel"]
    pbook = c3.selectbox("At sportsbook", promo_books, format_func=book, key="promo_book")
    pboost = c4.number_input("Boost (%)", min_value=5, max_value=200, value=int(round(boost * 100)) or 25, step=5,
                             key="promo_boost", disabled=kind == "Bonus bet") / 100
    res = edges.promo_conversions(lines, promo_books, pbook, amount, "bonus" if kind == "Bonus bet" else "boost",
                                  pboost, n=50)
    res = res[res["game"].isin(open_games)].head(3) if len(res) else res
    if res.empty:
        notice("No game has moneylines at both sportsbooks right now. Update game odds and try again.")
        return
    cards = []
    what = "bonus bet" if kind == "Bonus bet" else f"{pboost:.0%} boosted bet"
    for i, r in enumerate(res.itertuples(), 1):
        steps = [f"Bet your {esc(ui.stake_text(r.bet_stake))} {what} on <b>{esc(TEAM_NAME.get(r.bet_team, r.bet_team))}</b> "
                 f"at {esc(book(r.bet_book))} ({american(r.bet_price).replace('-', '−')})",
                 f"Bet <b>{r.hedge_stake:,.2f}u</b> cash on <b>{esc(TEAM_NAME.get(r.hedge_team, r.hedge_team))}</b> "
                 f"at {esc(book(r.hedge_book))} ({american(r.hedge_price).replace('-', '−')})"]
        cards.append(ui.promo_card("Best" if i == 1 else f"Option {i}", steps, money(r.locked), r.rate,
                                   f"{r.game.replace('@', ' at ')}"))
    st.markdown(f"<div class='cols'>{''.join(cards)}</div>", unsafe_allow_html=True)
    hint(f"Prices from {stamp(lines_path)}. Check both prices in the apps before betting: if either moved, the amount "
         f"you keep changes. Place the second bet right after the first.")


with tabs[1]:
    ml_bp = ml_book_prices(lines, parlay_books) if lines else pd.DataFrame()
    if ml_bp.empty:
        notice("Game odds aren't loaded yet. Use <b>Update game odds</b> in the sidebar.")
    else:
        mode = st.radio("Show", list(MODES), format_func=MODES.get, horizontal=True, index=1,
                        key="ml_mode", label_visibility="collapsed")
        if mode == "value":
            hint(VALUE_HINT.format(fair="the sharpest sportsbook's price with its cut removed, Pinnacle first",
                                   when=stamp(lines_path)))
            st.markdown(value_singles(edges.ml_value(lines, parlay_books), "Single bets priced above fair"),
                        unsafe_allow_html=True)
        else:
            hint("One parlay for each risk level, all legs at one sportsbook, one team per game. Each is the parlay "
                 "most likely to hit in its payout range. Every parlay pays at least even money."
                 + (" Games that already started are left out." if started else "")
                 + f" Without a boost these are for fun: in tests on {track.FIRST}–{track.LAST} games, parlays picked "
                   f"from {SOURCES[source]} lost about {-track.ROI_ALL[source]:.0%} of what was bet, because "
                   f"sportsbooks take a cut on every leg. A profit boost is what makes them pay: type yours in the "
                   f"sidebar and use Best value.")
        risk_columns("ML", for_mode(legs_ml, mode), ml_bp, ["home", "away", "side"], mode=mode,
                     max_legs=6, pool_size=18)
        teaser_block()
        fm = edges.fair_ml(lines)
        if len(fm):
            fm = fm.assign(game=fm["away"] + "@" + fm["home"],
                           label=lambda x: np.where(x["side"] == "home", x["home"], x["away"]))
            fm["label"] = fm["label"].map(lambda t: f"{TEAM_NAME.get(t, t)} to win")
            fm = fm[fm["game"].isin(open_games)].sort_values("label")
        boost_checker("ML", fm)
        promo_block()
    track_block()

with tabs[2]:
    td_bp = td_book_prices(props, parlay_books) if props else pd.DataFrame()
    if td_bp.empty or legs_td.empty:
        notice("Sportsbook touchdown odds aren't loaded yet. Use <b>Update sportsbook touchdown odds</b> in the "
               "sidebar. Chances to score come from Kalshi; the parlays need your sportsbooks' prices.")
    else:
        mode_td = st.radio("Show", list(MODES), format_func=MODES.get, horizontal=True, index=1,
                           key="td_mode", label_visibility="collapsed")
        if mode_td == "value":
            hint(VALUE_HINT.format(fair="Kalshi's price", when=stamp(props_path))
                 + f" In tests on 2026 prices, touchdown parlays needed about a {track.TD_BOOST_NEEDED:.0%} boost "
                   f"to pay off.")
            st.markdown(value_singles(edges.td_value(props, kalshi, parlay_books), "Touchdown bets priced above fair"),
                        unsafe_allow_html=True)
        else:
            hint("One parlay for each risk level, all legs at one sportsbook, one player per game. Each is the parlay "
                 "most likely to hit in its payout range. Players priced over +700 are left out."
                 + (" Games that already started are left out." if started else "")
                 + " If a player in your parlay doesn't play, DraftKings and FanDuel void that leg and pay the rest "
                   "at lower odds.")
        risk_columns("TD", for_mode(legs_td, mode_td), td_bp, ["home", "away", "player"], mode=mode_td,
                     max_legs=4, pool_size=16, max_leg_price=8.0)
        kc = kalshi.dropna(subset=["p_kalshi"]) if len(kalshi) and "p_kalshi" in kalshi else pd.DataFrame()
        if len(kc):
            kc = kc.assign(game=kc["away"] + "@" + kc["home"], label=kc["player"] + " to score",
                           p_fair=kc["p_kalshi"])
            kc = kc[kc["game"].isin(open_games)].sort_values("volume", ascending=False).drop_duplicates("label")
            kc = kc.sort_values("label")
        boost_checker("TD", kc)

st.write("")
with st.expander("How to read this page"):
    st.markdown("""
- **This week's bets** (top of the page) lists every bet with positive expected value (EV: the fair chance of
  winning times what it pays, minus 1), ranked by expected profit, with a suggested stake: a quarter of the Kelly
  amount for your bankroll (a tenth for experimental bets), never more than 3% of it. Tiers say how sure the edge is:
  *Boost math* (the boost creates it), *Proven, 17 seasons* (the underdog +6 parlay), *Priced above fair* (a price beats
  Pinnacle's no-vig chance or Kalshi's), *Experimental* (the coach fade: found in 2002–2026 data, not yet proven).
- **Win chance** comes from the source picked under **Win chances from** in the sidebar. *Your model + Vegas line*
  (the default) blends your stats with the betting line; it was the most accurate in tests on 2010 to 2026 games.
  *Your model* uses only team and quarterback stats, no betting lines. *Vegas* is the betting market's price with the
  sportsbook's cut removed. When your number and Vegas differ by 8 or more points, the game says **Vegas differs**.
- **Touchdown chance** comes from your touchdown model (each player's recent share of his team's scoring chances
  times the team's projected points), or from Kalshi in Vegas mode.
- **Who's playing**: each game lists this week's injury report. Players ruled Out or Doubtful, or on injured
  reserve, are left out of the touchdown chances and their touches go to teammates at the same position. If a
  starting quarterback is ruled out, the game is re-run with his backup. Inactives come about 90 minutes before
  kickoff; players marked Questionable are the ones to check.
- **Wins** is your profit in units (1u = your usual bet) at the best odds among your sportsbooks. Parlays use one sportsbook for every leg, the
  one that pays the most for that parlay. **Chance all hit** multiplies each leg's chance.
- **Risk levels**: Safer parlays pay less but hit more often; Long Shot parlays pay the most and hit the least.
- **Profit boost**: type the boost from your sportsbook app in the sidebar. Every parlay shows the boost it needs to be
  worth it, judged by fair chances (Pinnacle's price with its cut removed for teams, Kalshi's for touchdowns).
- **Best value** ranks parlays by expected payout at those fair chances, with your boost counted, and lists single bets
  priced above fair. Without a boost, only legs that pay more than their fair chance are used.
- **Underdog +6 parlay**: two underdogs of +1.5 to +2.5, each given 6 extra points. Legs like these hit 77% from
  2010 to 2026, and two-team bets at −120 returned +10.5%. Sportsbooks list it under Teasers (6 points).
- **Bonus bets and boosts**: bet the promo on one team and cash on the other at another sportsbook; the site sizes the
  second bet so you keep the same amount whichever team wins.
- **Track record** (bottom of ML Parlays): what each kind of bet would have won or lost each season from 2010 on.
  Without a boost the site's parlays lost about 3%; with a 30% boost every risk level made money over the years,
  though not every season.
- Sportsbooks take a cut on every leg, so over many weeks parlays lose more often than not.
- Sports betting is legal only in some states, usually from age 21. Bet only what you can afford to lose. This is
  not financial advice. Free, confidential help: 1-800-GAMBLER.
""")
