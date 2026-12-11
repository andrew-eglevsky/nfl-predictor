"""Generate a *synthetic* NFL history in the exact nflverse games.csv schema (plus a
team-game EPA table) so the whole pipeline can be tested without network access.

The league is simulated: latent team offense/defense that drift week to week, QBs with
individual value who get hurt, change teams and retire, declining home-field advantage,
scores built from touchdowns and field goals (so 3/7 key numbers appear), and a sharp
"market" that sees the true strengths with a little noise. Numbers produced from this data
say nothing about real NFL accuracy; it only checks that the code runs end-to-end and that
leakage-free models behave sensibly (e.g. the market should be hard to beat).
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

FR = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB",
      "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ",
      "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
_KEYS = itertools.count()
DOMES = {"ATL", "DET", "IND", "MIN", "NO", "ARI", "DAL", "HOU", "LV"}


def raw_abbr(fr, season):
    if fr == "LV" and season < 2020:
        return "OAK"
    if fr == "LAC" and season < 2017:
        return "SD"
    if fr == "LA" and season < 2016:
        return "STL"
    return fr


def ml_from_p(p, vig=0.045):
    p = np.clip(p * (1 + vig / 2), 0.01, 0.99)
    return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p).round()


def team_score(rng, mu):
    mu = max(mu, 3.0)
    td = rng.poisson(0.62 * mu / 7)
    fg = rng.poisson(0.38 * mu / 3)
    pts = 7 * td + 3 * fg
    pts -= rng.binomial(td, 0.04)                 # missed XP
    pts += 2 * rng.binomial(1, 0.03)              # safety
    return int(max(pts, 0))


def simulate(seasons=range(1999, 2027), seed=7, partial_last_week=13):
    rng = np.random.default_rng(seed)
    off = dict(zip(FR, rng.normal(0, 3, 32)))
    dfn = dict(zip(FR, rng.normal(0, 3, 32)))
    qb_val, qb_team, n_qb = {}, {}, 0

    def new_qb(team, mean=-1.0):
        nonlocal n_qb
        n_qb += 1
        q = f"00-{n_qb:07d}"
        qb_val[q] = rng.normal(mean, 2.5)
        return q

    starter = {t: new_qb(t, 0.0) for t in FR}
    games, tgs = [], []
    for season in seasons:
        # offseason: regression + turnover; QB churn
        for t in FR:
            off[t] = 0.6 * off[t] + rng.normal(0, 2.2)
            dfn[t] = 0.6 * dfn[t] + rng.normal(0, 2.2)
            if rng.random() < 0.12:
                starter[t] = new_qb(t)
        if rng.random() < 0.7:  # a veteran QB changes teams
            a, b = rng.choice(FR, 2, replace=False)
            starter[a], starter[b] = starter[b], starter[a]
        hfa = 2.8 - 1.2 * (season - 1999) / 26
        n_weeks = 18 if season >= 2021 else 17
        order = list(rng.permutation(FR))
        bye_week = {}
        for i in range(16):
            for t in order[2 * i: 2 * i + 2]:
                bye_week[t] = 5 + i // 2
        week1 = pd.Timestamp(f"{season}-09-08") + pd.offsets.Week(weekday=6)
        record = {t: 0 for t in FR}
        last_week = n_weeks if season < max(seasons) else partial_last_week + 4
        for week in range(1, n_weeks + 1):
            avail = [t for t in rng.permutation(FR) if bye_week[t] != week]
            sunday = week1 + pd.Timedelta(weeks=week - 1)
            for gi in range(0, len(avail) - 1, 2):
                h, a = avail[gi], avail[gi + 1]
                day = sunday - pd.Timedelta(days=3) if gi == 0 else (sunday + pd.Timedelta(days=1) if gi == 2 else sunday)
                g = dict(season=season, game_type="REG", week=week, home_fr=h, away_fr=a, gameday=day,
                         neutral=int(rng.random() < 0.01), hfa=hfa)
                games.append(g)
            for t in FR:  # weekly drift
                off[t] += rng.normal(0, 0.35)
                dfn[t] += rng.normal(0, 0.35)
        # attach strengths and simulate this season's regular games
        season_games = [g for g in games if g["season"] == season and "home_score" not in g]
        for g in season_games:
            _play(rng, g, off, dfn, qb_val, starter, new_qb, record, tgs,
                  played=(g["week"] <= partial_last_week or season < max(seasons)))
        if season < max(seasons):
            seeds = sorted(FR, key=lambda t: (-record[t], rng.random()))[:8]
            sb_day = week1 + pd.Timedelta(weeks=n_weeks + 3)
            rounds = [("DIV", [(seeds[0], seeds[7]), (seeds[1], seeds[6]), (seeds[2], seeds[5]), (seeds[3], seeds[4])])]
            alive = None
            for rnd_i, rnd in enumerate(["DIV", "CON", "SB"]):
                pairs = rounds[0][1] if rnd == "DIV" else [(alive[i], alive[-1 - i]) for i in range(len(alive) // 2)]
                winners = []
                for h, a in pairs:
                    g = dict(season=season, game_type=rnd, week=n_weeks + 1 + rnd_i, home_fr=h, away_fr=a,
                             gameday=sb_day - pd.Timedelta(weeks=2 - rnd_i), neutral=int(rnd == "SB"), hfa=hfa)
                    _play(rng, g, off, dfn, qb_val, starter, new_qb, record, tgs, played=True)
                    games.append(g)
                    winners.append(h if g["home_score"] > g["away_score"] else a)
                alive = winners

    df = pd.DataFrame(games)
    df["home_team"] = [raw_abbr(t, s) for t, s in zip(df["home_fr"], df["season"])]
    df["away_team"] = [raw_abbr(t, s) for t, s in zip(df["away_fr"], df["season"])]
    df["game_id"] = [f"{s}_{w:02d}_{a}_{h}" for s, w, a, h in zip(df["season"], df["week"], df["away_team"], df["home_team"])]
    df["location"] = np.where(df["neutral"] == 1, "Neutral", "Home")
    df["gametime"] = np.where(df["gameday"].dt.dayofweek == 6, "13:00", "20:15")
    df["gameday"] = df["gameday"].dt.strftime("%Y-%m-%d")
    df["div_game"] = [int(FR.index(h) // 4 == FR.index(a) // 4) for h, a in zip(df["home_fr"], df["away_fr"])]
    df["roof"] = np.where(df["home_fr"].isin(DOMES), "dome", "outdoors")
    df.loc[df["roof"] == "dome", ["temp", "wind"]] = np.nan
    df["result"] = df["home_score"] - df["away_score"]
    df["total"] = df["home_score"] + df["away_score"]
    p = norm.cdf(df["spread_line"] / 13.3)
    df["home_moneyline"], df["away_moneyline"] = ml_from_p(p), ml_from_p(1 - p)
    df["home_qb_name"], df["away_qb_name"] = df["home_qb_id"], df["away_qb_id"]
    df.loc[df["home_score"].isna(), ["home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"]] = np.nan
    tg = pd.DataFrame(tgs)
    tg = tg.merge(df[["game_id", "_key"]], on="_key").drop(columns="_key")
    return df.drop(columns=["home_fr", "away_fr", "hfa", "_key"]), tg


def _play(rng, g, off, dfn, qb_val, starter, new_qb, record, tgs, played):
    h, a = g["home_fr"], g["away_fr"]
    qh, qa = starter[h], starter[a]
    if rng.random() < 0.06:  # injury: backup starts
        qh = new_qb(h, qb_val[starter[h]] - 4.5)
    if rng.random() < 0.06:
        qa = new_qb(a, qb_val[starter[a]] - 4.5)
    wind = 0 if h in DOMES else float(np.clip(rng.gamma(2.0, 4.0), 0, 35))
    temp = 70 if h in DOMES else float(rng.normal(55, 18))
    base = 20.5 + 0.08 * (g["season"] - 1999) - 0.12 * max(wind - 12, 0)
    hfa = 0 if g["neutral"] else g["hfa"]
    mu_h = base + off[h] + qb_val[qh] - dfn[a] + hfa / 2
    mu_a = base + off[a] + qb_val[qa] - dfn[h] - hfa / 2
    g.update(wind=wind, temp=temp, home_qb_id=qh, away_qb_id=qa, _key=next(_KEYS))
    g["spread_line"] = round((mu_h - mu_a + rng.normal(0, 1.2)) * 2) / 2
    g["total_line"] = round((mu_h + mu_a + rng.normal(0, 2.0)) * 2) / 2
    if not played:
        g["home_score"] = g["away_score"] = np.nan
    else:
        pace = rng.normal(1, 0.08)
        hs, as_ = team_score(rng, mu_h * pace), team_score(rng, mu_a * pace)
        while g["game_type"] != "REG" and hs == as_:
            hs += 3 if rng.random() < 0.5 else 0
            as_ += 0 if hs > as_ else 3
        g["home_score"], g["away_score"] = hs, as_
        record[h] += hs > as_
        record[a] += as_ > hs
        for t, o, q, dd in ((h, a, qh, mu_h - mu_a), (a, h, qa, mu_a - mu_h)):
            e = 0.02 * (off[t] + qb_val[q] - dfn[o]) + rng.normal(0, 0.12)
            de = 0.02 * (off[o] + qb_val[qh if o == h else qa] - dfn[t]) + rng.normal(0, 0.12)
            tgs.append(dict(_key=g["_key"], team=raw_abbr(t, g["season"]), season=g["season"],
                            off_plays=62, off_epa=e, off_pass_epa=e + rng.normal(0.03, 0.1),
                            off_rush_epa=e + rng.normal(-0.06, 0.1), off_sr=0.45 + e / 2,
                            def_epa=de, pbp_qb_id=q, qb_dropbacks=36,
                            qb_epa_db=0.03 * qb_val[q] + rng.normal(0, 0.15)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "synthetic"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    games, tg = simulate()
    games.to_csv(out / "games.csv", index=False)
    tg.to_csv(out / "team_games.csv", index=False)
    print(f"wrote {len(games)} games, {len(tg)} team-games -> {out}")
