"""Look and feel for the app: styles and the HTML for each piece (no Streamlit calls here, so the
same pieces render in scripts/ui_preview.py for checking the design).

Design: warm paper. Cream page, soft off-white panels, near-black serif type (Gelasio), one copper
accent for the selected tab and the win-chance tracks. Small spaced capitals for dates and labels.
Each week is a list of games grouped by day; clicking a game opens its details and touchdown chances.
"""
from __future__ import annotations

import html
from datetime import datetime

FONTS = "https://fonts.googleapis.com/css2?family=Gelasio:wght@400;500;600;700&display=swap"

CSS = f"""
<style>
@import url('{FONTS}');
:root {{
  --bg: #EDE7E1; --card: #F8F4F0; --chip: #EFE7DF; --box: #ECE1D6; --rule: #E6DED6; --edge: #D9D0C7;
  --ink: #1A1512; --muted: #50463F; --soft: #7C7068; --track: #CDC6BF;
  --copper: #A3471A; --copper-ink: #8F360C; --copper-tint: #F3E3D6;
  --good: #4D6A43; --good-tint: #E2E8D8; --bad: #8E2F23; --bad-tint: #F2DCD6;
  --text: 'Gelasio', Georgia, 'Times New Roman', serif;
  --shadow: 0 0 0 1px rgba(110, 80, 50, .06), 0 1px 3px rgba(110, 80, 50, .07);
}}
.stApp {{ background: var(--bg); color: var(--ink); font-variant-numeric: lining-nums; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-baseweb="tab"] p, [data-baseweb="select"] div, [data-baseweb="tag"] span {{ font-family: var(--text); }}
.block-container {{ max-width: 1160px; padding-top: 2.6rem; padding-bottom: 4rem; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--rule); }}
[data-baseweb="tab"] p {{ font-size: 17px; font-weight: 400; color: var(--ink); }}
[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--copper-ink); }}
[data-baseweb="tab-highlight"] {{ background-color: var(--copper); }}
[data-baseweb="tab-border"] {{ background-color: var(--edge); }}
[data-testid="stExpander"] details {{ border: 0; border-radius: 14px; background: var(--card); box-shadow: var(--shadow); }}

.caps {{ text-transform: uppercase; letter-spacing: .14em; }}

/* header */
.wk-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 12px 40px; flex-wrap: wrap;
  margin: 0 0 8px; }}
.wk-title {{ font-weight: 500; font-size: 60px; line-height: 1; letter-spacing: -.03em; margin: 0; }}
.wk-dates {{ font-size: 12.5px; color: var(--muted); margin: 10px 0 0; }}
.wk-note {{ max-width: 44ch; font-size: 13.5px; line-height: 1.55; color: var(--soft); margin: 0; text-align: right; }}
.wk-hint {{ font-size: 14px; line-height: 1.55; color: var(--muted); margin: 6px 0 14px; max-width: 72ch; }}

/* a day of games */
.day {{ font-size: 14px; font-weight: 600; margin: 28px 0 10px 2px; }}
.list {{ background: var(--card); border-radius: 14px; box-shadow: var(--shadow); padding: 0 16px; }}
.gm + .gm {{ border-top: 1px solid var(--rule); }}
.gm summary {{ display: block; list-style: none; cursor: pointer; }}
.gm summary::-webkit-details-marker {{ display: none; }}
.gm summary:focus-visible {{ outline: 2px solid var(--copper); outline-offset: 2px; border-radius: 8px; }}
.row {{ display: grid; align-items: center; gap: 16px; padding: 11px 0;
  grid-template-columns: 82px minmax(0, 1fr) 46px minmax(100px, 160px) 46px minmax(0, 1fr) 136px 12px;
  grid-template-areas: "time away apct track hpct home proj chev"; }}
.c-time {{ grid-area: time; }}
.chip {{ display: inline-block; background: var(--chip); border-radius: 8px; padding: 6px 10px; font-size: 13.5px;
  white-space: nowrap; }}
.c-time em {{ display: block; font-style: normal; font-size: 11.5px; color: var(--copper-ink); margin: 5px 0 0 2px; }}
.c-away {{ grid-area: away; }} .c-home {{ grid-area: home; }}
.c-apct {{ grid-area: apct; }} .c-hpct {{ grid-area: hpct; }} .c-track {{ grid-area: track; }}
.name {{ font-size: 16.5px; font-weight: 700; line-height: 1.25; }}
.line {{ font-size: 12.5px; color: var(--muted); margin-top: 3px; }}
.line b {{ color: var(--ink); font-weight: 400; }}
.pct {{ font-size: 19px; text-align: center; font-variant-numeric: lining-nums tabular-nums; }}
.track {{ position: relative; height: 3px; border-radius: 2px; background: var(--track); }}
.track i {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 2px;
  background: linear-gradient(90deg, #BC7444, var(--copper)); }}
.track u {{ position: absolute; top: 50%; width: 12px; height: 12px; margin: -6px 0 0 -6px; border-radius: 50%;
  background: #FDFBF9; border: 2px solid var(--copper); }}
.c-proj {{ grid-area: proj; background: var(--box); border-radius: 8px; padding: 7px 10px; text-align: center; }}
.c-proj span {{ display: block; font-size: 9.5px; color: var(--muted); }}
.c-proj b {{ display: block; font-size: 13.5px; font-weight: 700; margin-top: 2px; white-space: nowrap; }}
.c-chev {{ grid-area: chev; justify-self: end; width: 7px; height: 7px; margin-top: -4px; transform: rotate(45deg);
  border-right: 1.5px solid var(--soft); border-bottom: 1.5px solid var(--soft); transition: transform .15s; }}
.gm[open] .c-chev {{ transform: rotate(225deg); margin-top: 4px; }}

/* inside an open game */
.more {{ padding: 2px 0 18px 98px; }}
.facts {{ display: flex; flex-wrap: wrap; gap: 6px 28px; font-size: 13.5px; color: var(--muted); margin: 0 0 12px; }}
.facts b {{ color: var(--ink); font-weight: 700; }}
.flag {{ font-size: 13.5px; line-height: 1.55; color: var(--copper-ink); background: var(--copper-tint);
  border-left: 3px solid var(--copper); border-radius: 4px; padding: 8px 12px; margin: 0 0 14px; max-width: 80ch; }}
.tds {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px 40px; }}
.td-team {{ font-size: 12.5px; font-weight: 600; padding: 4px 0 7px; border-bottom: 1px solid var(--edge); }}
.td {{ display: grid; grid-template-columns: minmax(0, 1fr) 64px 40px; gap: 12px; align-items: center; padding: 7px 0; }}
.td + .td {{ border-top: 1px solid var(--rule); }}
.td .name {{ font-size: 14.5px; }}
.td .line {{ font-size: 12px; }}
.td-bar {{ height: 3px; border-radius: 2px; background: var(--track); overflow: hidden; }}
.td-bar b {{ display: block; height: 100%; background: linear-gradient(90deg, #BC7444, var(--copper)); }}
.td-pct {{ font-size: 15.5px; text-align: right; font-variant-numeric: lining-nums tabular-nums; }}
.empty {{ font-size: 13.5px; color: var(--muted); margin: 4px 0; }}
.inj {{ margin: 0 0 14px; }}
.inj-h {{ font-size: 12.5px; font-weight: 600; margin: 0 0 4px; }}
.inj p {{ font-size: 13.5px; line-height: 1.55; color: var(--muted); margin: 0 0 2px; }}
.inj p b {{ color: var(--ink); font-weight: 700; }}
.inj .out {{ color: var(--copper-ink); }}

/* parlays */
.pc {{ background: var(--card); border-radius: 14px; box-shadow: var(--shadow); padding: 16px 18px 14px; margin-bottom: 12px; }}
.pc-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }}
.pc-title {{ font-size: 21px; font-weight: 500; letter-spacing: -.01em; }}
.pc-sub {{ font-size: 13px; line-height: 1.5; color: var(--muted); margin: 3px 0 10px; }}
.pc-legs {{ list-style: none; padding: 0; margin: 0; }}
.pc-legs li {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 1px 12px; padding: 9px 0;
  border-top: 1px solid var(--rule); }}
.pc-legs .name {{ font-size: 15px; }}
.pc-legs .odds {{ font-size: 14.5px; text-align: right; font-variant-numeric: lining-nums tabular-nums; }}
.pc-legs small {{ grid-column: 1 / -1; font-size: 12.5px; color: var(--muted); }}
.pc-pay {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; background: var(--box); border-radius: 8px;
  padding: 9px 12px; margin-top: 4px; }}
.pc-pay span {{ display: block; font-size: 9.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .14em; }}
.pc-pay b {{ display: block; font-size: 19px; font-weight: 700; margin-top: 2px; font-variant-numeric: lining-nums tabular-nums; }}
.badge {{ font-size: 12px; padding: 3px 10px; border-radius: 999px; white-space: nowrap; }}
.boost {{ margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--rule); font-size: 13px; line-height: 1.45;
  color: var(--muted); }}
.boost b.yes {{ color: var(--good); font-weight: 600; }}
.boost b.no {{ color: var(--muted); font-weight: 600; }}
.vl {{ background: var(--card); border-radius: 14px; box-shadow: var(--shadow); padding: 4px 16px 6px; margin: 0 0 18px; }}
.vl-h {{ font-size: 14px; font-weight: 600; padding: 12px 0 6px; }}
.vl-row {{ display: flex; justify-content: space-between; gap: 16px; align-items: center; padding: 10px 0;
  border-top: 1px solid var(--rule); }}
.vl-num {{ text-align: right; white-space: nowrap; }}
.vl-num b {{ display: block; color: var(--good); font-size: 17px; font-weight: 600; }}
.vl-num span {{ font-size: 12px; color: var(--soft); }}
.section-h {{ font-size: 19px; font-weight: 600; margin: 34px 0 4px; }}
.cols {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; align-items: start; }}
.cols1 {{ max-width: 520px; }}
.bets {{ margin: 10px 0 22px; }}
.bets .vl-num b {{ color: var(--ink); }}
.bets-sum {{ font-size: 12.5px; color: var(--soft); margin: 8px 0 6px; }}
.rec {{ margin-top: 8px; font-size: 12.5px; line-height: 1.45; color: var(--soft); }}
.tr-wrap {{ overflow-x: auto; background: var(--card); border-radius: 14px; box-shadow: var(--shadow);
  padding: 4px 14px 8px; max-width: 900px; margin-bottom: 18px; }}
.tr {{ width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: lining-nums tabular-nums; }}
.tr th {{ text-align: right; font-weight: 600; font-size: 12px; line-height: 1.3; color: var(--muted);
  padding: 12px 8px 8px; border-bottom: 1px solid var(--rule); vertical-align: bottom; }}
.tr td {{ text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
.tr th:first-child, .tr td:first-child {{ text-align: left; }}
.tr td.pos {{ color: var(--good); }}
.tr td.neg {{ color: var(--bad); }}
.tr tfoot td {{ font-weight: 700; border-bottom: 0; padding-top: 9px; }}
.tr tfoot tr + tr td {{ font-weight: 400; color: var(--muted); padding-top: 2px; }}
@media (max-width: 760px) {{ .cols {{ grid-template-columns: 1fr; }} }}
.badge.good {{ background: var(--good-tint); color: var(--good); }}
.badge.fair {{ background: var(--chip); color: var(--muted); }}
.badge.costly {{ background: var(--bad-tint); color: var(--bad); }}
.opts summary {{ display: flex; align-items: center; gap: 10px; list-style: none; cursor: pointer; font-size: 14px;
  color: var(--muted); padding: 2px 2px 12px; }}
.opts summary::-webkit-details-marker {{ display: none; }}
.opts summary::after {{ content: ""; width: 6px; height: 6px; margin-top: -4px; transform: rotate(45deg);
  border-right: 1.5px solid var(--soft); border-bottom: 1.5px solid var(--soft); }}
.opts[open] summary::after {{ transform: rotate(225deg); margin-top: 3px; }}
.opts summary:focus-visible {{ outline: 2px solid var(--copper); outline-offset: 2px; border-radius: 6px; }}
.notice {{ background: var(--card); border-radius: 14px; box-shadow: var(--shadow); padding: 16px 18px;
  font-size: 15px; line-height: 1.55; margin: 14px 0; max-width: 72ch; }}
.notice b {{ font-weight: 700; }}

.side-meta {{ font-size: 13.5px; color: var(--muted); line-height: 1.7; margin: 4px 0 8px; }}
.side-meta b {{ color: var(--ink); font-weight: 600; }}

@media (prefers-reduced-motion: reduce) {{ .c-chev {{ transition: none; }} }}
@media (max-width: 760px) {{
  .wk-title {{ font-size: 46px; }}
  .wk-note {{ text-align: left; }}
  .list {{ padding: 0 14px; }}
  .row {{ grid-template-columns: minmax(0, 1fr) 46px; gap: 8px 12px; padding: 14px 0;
    grid-template-areas: "time chev" "away apct" "track track" "home hpct" "proj proj"; }}
  .pct {{ text-align: right; }}
  .c-track {{ margin: 4px 0; }}
  .c-proj {{ display: flex; gap: 8px; align-items: baseline; justify-self: start; }}
  .c-proj b {{ margin: 0; }}
  .more {{ padding-left: 0; }}
  .tds {{ grid-template-columns: 1fr; }}
  .td {{ grid-template-columns: minmax(0, 1fr) 40px; }}
  .td-bar {{ display: none; }}
}}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def money(x: float) -> str:
    """An amount in units: '1.52u'."""
    return f"{x:,.2f}u"


def stake_text(x: float) -> str:
    """'1u' for whole units, '1.5u' otherwise."""
    return f"{x:,.0f}u" if float(x).is_integer() else f"{x:,.2f}".rstrip("0").rstrip(".") + "u"


def odds_text(american: str, book: str) -> str:
    return f"{esc(american.replace('-', '−'))} at {esc(book)}" if american else ""


def clock(t: datetime) -> str:
    return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"


def day_text(t: datetime) -> str:
    return f"{t:%A}, {t:%B} {t.day}"


def date_range(first: datetime, last: datetime) -> str:
    a, b = day_text(first), day_text(last)
    return a if a == b else f"{a} to {b}"


def header(week: int, dates: str, note: str) -> str:
    return (f"<header class='wk-head'><div><div class='wk-title'>Week {week}</div>"
            f"<p class='wk-dates caps'>{esc(dates)}</p></div><p class='wk-note'>{esc(note)}</p></header>")


def hint(text: str) -> str:
    return f"<p class='wk-hint'>{esc(text)}</p>"


def notice(html_text: str) -> str:
    """A calm boxed message; html_text may contain <b>."""
    return f"<div class='notice'>{html_text}</div>"


def track(p_away: float, label: str = "") -> str:
    """Win-chance track: away on the left, home on the right; copper fills the away side up to a
    pebble where the chances split."""
    w = min(max(p_away, 0), 1) * 100
    return (f"<div class='track' role='img' aria-label='{esc(label)}'><i style='width:{w:.0f}%'></i>"
            f"<u style='left:{w:.0f}%'></u></div>")


def team_line(odds: str, pay: str) -> str:
    """'+172 at DraftKings, 1u wins 1.72u' (either part may be empty)."""
    text = ", ".join(x for x in (odds, pay) if x)
    return f"<div class='line'>{text}</div>" if text else ""


def matchup_row(*, kickoff: datetime, away_name: str, home_name: str, p_away: float, p_home: float,
                away_odds: str = "", home_odds: str = "", away_pay: str = "", home_pay: str = "",
                projected: str = "", spread: str = "", total: str = "", qbs: str = "", flag: str = "",
                tds: str = "", facts: list[tuple[str, str]] | None = None, flag_tag: str = "Model differs",
                injuries: str = "", status: str = "") -> str:
    """One game as a list row; clicking it opens the line, quarterbacks, any model note and the
    touchdown chances (tds: HTML from td_columns)."""
    def tm(cls, name, odds, pay):
        return f"<div class='{cls}'><div class='name'>{esc(name)}</div>{team_line(odds, pay)}</div>"

    def pct(cls, p):
        return f"<div class='{cls} pct'>{p:.0%}</div>"
    tag = f"<em>{esc(flag_tag)}</em>" if flag else ""
    row = (f"<div class='row'><div class='c-time'><span class='chip'>{esc(status or clock(kickoff))}</span>{tag}</div>"
           f"{tm('c-away', away_name, away_odds, away_pay)}{pct('c-apct', p_away)}"
           f"<div class='c-track'>{track(p_away, f'{away_name} {p_away:.0%}, {home_name} {p_home:.0%}')}</div>"
           f"{pct('c-hpct', p_home)}{tm('c-home', home_name, home_odds, home_pay)}"
           f"<div class='c-proj'><span class='caps'>Projected</span><b>{esc(projected)}</b></div><div class='c-chev'></div></div>")
    if facts is None:
        facts = [("Spread", spread), ("Total", total)]
    facts = [(k, v) for k, v in list(facts) + [("Starting quarterbacks", qbs)] if v]
    more = ("<div class='facts'>" + "".join(f"<span>{k} <b>{esc(v)}</b></span>" for k, v in facts) + "</div>"
            if facts else "")
    more += f"<p class='flag'>{esc(flag)}</p>" if flag else ""
    more += injuries
    more += tds
    return f"<details class='gm'><summary>{row}</summary><div class='more'>{more}</div></details>"


def injury_report(teams: list[tuple[str, list[tuple[str, str, str]]]]) -> str:
    """teams: [(team name, [(status, player, position), ...]), ...] from this week's report."""
    lines = []
    for team, rows in teams:
        if not rows:
            continue
        parts = []
        for status in ("Out", "Doubtful", "Questionable", "Missed practice"):
            names = [f"{esc(n)} ({esc(pos)})" if pos else esc(n) for st, n, pos in rows if st == status]
            if names:
                cls = " class='out'" if status in ("Out", "Doubtful") else ""
                parts.append(f"<span{cls}>{status}:</span> " + ", ".join(names))
        lines.append(f"<p><b>{esc(team)}</b> " + ". ".join(parts) + ".</p>")
    if not lines:
        return ""
    return "<div class='inj'><div class='inj-h caps'>Injury report</div>" + "".join(lines) + "</div>"


def day_list(day: str, rows: list[str]) -> str:
    return f"<div class='day caps'>{esc(day)}</div><div class='list'>{''.join(rows)}</div>"


def td_rows(team_name: str, rows: list[dict]) -> str:
    """One team's touchdown chances. rows: dicts with player, p (0-1), odds (text), pay (html)."""
    head = f"<div class='td-team caps'>{esc(team_name)}</div>"
    if not rows:
        return head + "<p class='empty'>No touchdown prices for this team yet.</p>"
    return head + "".join(
        f"<div class='td'><div><div class='name'>{esc(r['player'])}</div>"
        f"{team_line(', '.join(x for x in (r.get('tag', ''), r['odds']) if x), r['pay'])}</div>"
        f"<div class='td-bar'><b style='width:{min(r['p'], 1) * 100:.0f}%'></b></div>"
        f"<div class='td-pct'>{r['p']:.0%}</div></div>" for r in rows)


def td_columns(blocks: list[str], empty: str = "") -> str:
    """Side-by-side team blocks from td_rows (stacked on phones)."""
    if not blocks:
        return f"<p class='empty'>{esc(empty)}</p>" if empty else ""
    return "<div class='tds'>" + "".join(f"<div>{b}</div>" for b in blocks) + "</div>"


def parlay_card(title: str, badge: tuple[str, str] | None, legs: list[dict], pays: str, wins_label: str,
                wins: str, chance: float, sub: str = "", foot: str = "") -> str:
    """legs: dicts with label, p (0-1), odds (text). badge: (css class, text) or None for no badge."""
    items = "".join(f"<li><span class='name'>{esc(l['label'])}</span><span class='odds'>{l['odds']}</span>"
                    f"<small>{l['p']:.0%} chance</small></li>" for l in legs)
    return (f"<article class='pc'><div class='pc-head'><span class='pc-title'>{esc(title)}</span>"
            + (f"<span class='badge {badge[0]}'>{esc(badge[1])}</span>" if badge else "") + "</div>"
            + (f"<p class='pc-sub'>{esc(sub)}</p>" if sub else "") + f"<ul class='pc-legs'>{items}</ul>"
            f"<div class='pc-pay'><div><span>Pays</span><b>{esc(pays)}</b></div>"
            f"<div><span>{wins_label}</span><b>{wins}</b></div>"
            f"<div><span>Chance all hit</span><b>{chance:.0%}</b></div></div>{foot}</article>")


def boost_line(text: str, good_text: str = "", good: bool = True) -> str:
    """Line at the foot of a parlay card: what boost it needs and what yours does."""
    tail = f" <b class='{'yes' if good else 'no'}'>{esc(good_text)}</b>" if good_text else ""
    return f"<div class='boost'>{esc(text)}{tail}</div>"


def bets_list(title: str, rows: list[dict], summary: str, empty: str) -> str:
    """The week's positive-EV bets. rows: label, detail, ev (0-1), units, tier."""
    head = f"<div class='vl-h'>{esc(title)}</div>"
    if not rows:
        return f"<div class='vl bets'>{head}<p class='empty'>{esc(empty)}</p></div>"
    items = "".join(
        f"<div class='vl-row'><div><div class='name'>{esc(r['label'])}</div><div class='line'>{esc(r['detail'])}</div></div>"
        f"<div class='vl-num'><b>{r['units']:g}u</b><span>EV +{r['ev']:.0%} · {esc(r['tier'])}</span></div></div>"
        for r in rows)
    return f"<div class='vl bets'>{head}{items}<p class='bets-sum'>{esc(summary)}</p></div>"


def record_line(text: str) -> str:
    """Small line under a parlay card: how this risk level did in the backtest."""
    return f"<div class='rec'>{esc(text)}</div>"


def track_table(df, cols: list[tuple[str, str]], seasons: int) -> str:
    """Season-by-season units won (+) or lost (-). cols: (column, heading)."""
    def cell(v: float) -> str:
        cls = "pos" if v > 0.05 else "neg" if v < -0.05 else ""
        return f"<td class='{cls}'>{v:+.1f}</td>".replace("-", "−") if abs(v) >= 0.05 else "<td>0.0</td>"
    head = "<tr><th>Season</th>" + "".join(f"<th>{esc(h)}</th>" for _, h in cols) + "</tr>"
    body = "".join("<tr><td>" + str(int(r["season"])) + "</td>" + "".join(cell(float(r[c])) for c, _ in cols) + "</tr>"
                   for _, r in df.iterrows())
    avg = "<tr><td>Per season</td>" + "".join(cell(float(df[c].sum()) / seasons) for c, _ in cols) + "</tr>"
    up = "<tr><td>Seasons up</td>" + "".join(f"<td>{int((df[c] > 0).sum())} of {len(df)}</td>" for c, _ in cols) + "</tr>"
    return (f"<div class='tr-wrap'><table class='tr'><thead>{head}</thead><tbody>{body}</tbody>"
            f"<tfoot>{avg}{up}</tfoot></table></div>")


def value_rows(title: str, rows: list[dict], empty: str) -> str:
    """Single bets priced above the fair price. rows: label, odds (text), fair (0-1), ev (0-1), pay (html)."""
    head = f"<div class='vl-h'>{esc(title)}</div>"
    if not rows:
        return f"<div class='vl'>{head}<p class='empty'>{esc(empty)}</p></div>"
    items = "".join(
        f"<div class='vl-row'><div><div class='name'>{esc(r['label'])}</div>"
        f"<div class='line'>{r['odds']}, {r['pay']}</div></div>"
        f"<div class='vl-num'><b>+{r['ev']:.0%}</b><span>fair chance {r['fair']:.0%}</span></div></div>" for r in rows)
    return f"<div class='vl'>{head}{items}</div>"


def promo_card(title: str, steps: list[str], keep: str, rate: float, sub: str = "") -> str:
    items = "".join(f"<li><span class='name'>{s}</span></li>" for s in steps)
    return (f"<article class='pc'><div class='pc-head'><span class='pc-title'>{esc(title)}</span></div>"
            + (f"<p class='pc-sub'>{esc(sub)}</p>" if sub else "") + f"<ul class='pc-legs'>{items}</ul>"
            f"<div class='pc-pay'><div><span>You keep</span><b>{keep}</b></div>"
            f"<div><span>Of the promo</span><b>{rate:.0%}</b></div><div><span>Either team wins</span><b>Same</b></div></div>"
            f"</article>")


def more_options(label: str, cards: list[str]) -> str:
    return f"<details class='opts'><summary>{esc(label)}</summary>{''.join(cards)}</details>" if cards else ""


def empty_card(title: str, text: str) -> str:
    return (f"<article class='pc'><div class='pc-head'><span class='pc-title'>{esc(title)}</span></div>"
            f"<p class='pc-sub' style='margin:6px 0 0'>{esc(text)}</p></article>")
