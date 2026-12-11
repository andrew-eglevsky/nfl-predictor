# nfl-predictor

Predict the winner, win probability and final score of every NFL game each week, and
measure how well it works with a leakage-free, season-by-season walk-forward backtest.

## Easiest way: the app (no command line after setup)

```bash
pip install -r requirements-app.txt
streamlit run app.py          # opens http://localhost:8501 in your browser
```

Tabs: **Matchups** (every game: each team's chance to win, best moneyline and what your bet
pays, projected score, spread/total, and every player's chance to score a touchdown with the
best odds), **Best bets** (single bets priced better than their true chance), **Moneyline
parlays**, **Touchdown parlays** and **Mix & match** (teams + scorers): many suggestions per
category (safest, best value, big payout, underdogs), one leg per game, each showing what your
bet amount wins and the chance every leg hits. Set your bet amount and sportsbooks in the
sidebar. Paste your Odds API key there or put it in `.streamlit/secrets.toml`. The command-line
tools below are still there for deeper use.

**Making money** (`nflpred/edges.py`, research in `scripts/parlay_lab.py` and `scripts/track_record.py`): the site
shows only bets worth making. Tabs: **Matchups | Parlays | TD Parlays**.

* **Parlays**: one pool of moneyline AND spread legs (spread legs on half-point lines only, priced at any line from
  the sharpest book's spread with `nflpred/margins.py`'s key-number margin model), one leg per game, one sportsbook.
  `edges.best_parlays` picks the parlay with the best expected profit for its risk, EV / (boosted price x sd of a
  hit), at fair chances (Pinnacle's no-vig price, power method) with your profit boost counted: the parlay that grows
  a bankroll fastest with Kelly stakes. No Safer / Balanced / Long Shot levels. Without a boost a parlay shows only
  when every leg is 1%+ above fair. Also: the **spread parlay** (a Wong teaser at the sportsbook: underdogs +1.5 to
  +2.5 teased 6 points; 77% of legs hit 2010-2026, +12.7% at -120), moneyline and spread singles priced above fair,
  a boost checker and a bonus-bet / boost converter.
* **TD Parlays**: the best touchdown parlay for your boost by the same rule (Kalshi's chances), and touchdown singles
  priced above Kalshi.

**This week's bets** (top of the page, `app.weekly_bets`): every bet with positive expected value (fair chance x
payout - 1), ranked by expected profit, with a suggested stake from the sidebar bankroll: a quarter of the Kelly
stake (a tenth for experimental bets), capped at 3% of bankroll. It covers the spread parlay, the best boosted
parlay (when you enter a boost), moneylines, spreads and touchdown props priced 2%+ (5%+ for touchdowns) above fair,
and the experimental head-coach fade (when one coach beat the spread by 5+ points a game over 3+ earlier meetings,
the other side covered 56.3% in 2002-2026; the site assumes 54%).

**Track record** (`nflpred/track.py`, `assets/track_record.csv`, rebuilt with `scripts/track_record.py` from the raw
nflverse games.csv): replaying the picker on every week 2010-2026 at closing prices, one boosted parlay a week (30%,
3+ legs) made +3.1u a season (the odds predicted +2.1u), up in 12 of 17 seasons, worst season -6.7u, hitting 48%
(it picked 3 favorites, almost never a spread leg); at the suggested stakes a 100u bankroll grew to 268u. The spread
parlay made +1.9u a season (13 of 17). Without a boost, parlays at normal prices lost about 3%. A picker that chases
the highest expected value instead (long shots) did worse once staked by Kelly (100u -> about 110u).

**Who's playing** (`nflpred/injuries.py`): each game shows this week's official injury report
(Out, Doubtful, Questionable; "Missed practice" before game statuses come out). Players ruled
Out or Doubtful, or on injured reserve/PUP/suspended (Sleeper's free player list and the
nflverse roster status), are dropped from the touchdown model, and their share goes to healthy
teammates at the same position (weighted by how recently they last played, so a long absence
isn't counted twice). When a team's expected starting quarterback is ruled out, the game model
re-runs with the next quarterback on Sleeper's depth chart (or, without that, the team's most
recent other starter still on its active roster), the same way it handles any starter change.

**Share it with friends:** push this folder to a GitHub repo, then deploy it free at
share.streamlit.io and add `ODDS_API_KEY` and `ADMIN_PASSWORD` under the app's Secrets.
Odds are fetched only when someone with the password presses Refresh, and every visitor sees
that saved copy, so credits don't grow with visitors. That copy is lost whenever the server restarts, so a
scheduled GitHub job (`.github/workflows/odds.yml`, `scripts/snapshot_odds.py`) also saves odds to `snapshots/`
on Tuesday, Thursday, Saturday and Sunday mornings (touchdown odds Thursday and Sunday; about 240 credits a month)
and the app loads the newest copy on startup. To turn it on, add `ODDS_API_KEY` under the GitHub repo's
Settings > Secrets and variables > Actions; to run it now, open Actions > Save odds > Run workflow. The free plan (500 credits) covers about
two line refreshes and one props refresh a week; refreshing several times a day needs a paid
plan. Check The Odds API's terms before showing their data on a public site.

## Quick start

```bash
pip install -r requirements.txt

# 1) Backtest 2010-present (downloads nflverse games.csv, ~2 MB; about 1 minute)
python scripts/run_backtest.py
#    ... add EPA features from play-by-play (downloads ~25 seasons of pbp, slow the first time)
python scripts/run_backtest.py --pbp

# 2) This week's picks (refreshes results + lines automatically)
python scripts/predict_week.py
python scripts/predict_week.py --season 2026 --week 15 --qb "KC=Gardner Minshew"

# 3) Prove there's no look-ahead leakage
python tests/test_leakage.py

# 3b) Feature lab: do advanced stats help - on their own, and on top of the betting line?
#     EPA, success rate, QB EPA, early-down EPA, garbage-time-filtered EPA, explosive plays,
#     turnover rate, CPOE, pass rate over expected, points per drive. Downloads play-by-play 2006+ once.
python scripts/feature_lab.py

# 3c) Round 2: special teams, sacks, penalties, 4th-down aggressiveness, drives per game, injuries,
#     referees, the OPENING line (does the model predict line moves?), weak spots, totals.
#     Downloads injuries/snap counts/rosters/officials (nflverse) and the free opening-line file
#     from aussportsbetting.com (personal use; if blocked, save it by hand as data/nfl.xlsx).
python scripts/feature_lab2.py

# 3d) Community strategies from r/sportsbook / r/algobetting, on real closing lines since 2006:
#     Wong teasers, unders (prime time, division, 50+, "under momentum"), home/divisional/big dogs,
#     road favorites, overreaction after a 14-pt cover/miss, luck regression. Uses games.csv only.
python scripts/reddit_lab.py

# 3e) Round 3: player value (WAR-style expected points above replacement, from play-by-play) so
#     injuries count by how good the missing player is; weather for winners (wind vs pass-heavy
#     teams, dome/warm teams in the cold); gradient-boosted trees on every stat; upsets (does
#     betting the model's underdogs at the real closing moneyline make money?); opening line.
python scripts/edge_lab.py
#     (section F: injuries by position group - O-line, D-line, linebackers, secondary - defenders
#     weighted by plays made, and betting against teams missing 2+ O-line starters)

# 3f) Touchdowns with injuries: teammates out (their touches go to others), own O-line, opponent's
#     defense; plus the model recalibrated on earlier weeks. Big sample (every player-game) and vs Kalshi:
python scripts/td_research.py --snaps --lab --test 2022 2023 2024 2025 2026
python scripts/td_vs_market.py --injuries --snapshots data/odds/hist/kalshi_*.json

# 3g) Player impact ratings for EVERY player (QB to cornerback, O-line included): who was on the
#     field each play (nflverse participation, 2016+) -> regularized plus-minus on EPA, refit weekly
#     with earlier plays only. Lineup strength minus injured players, tested like everything else.
#     Saves output/player_impact_latest.csv with every player's points-per-game impact.
python scripts/player_impact.py
```

## Betting tools (expected value)

```bash
# 4) Does any model strategy beat real closing lines? + "pick fewer games" accuracy table
python scripts/betting_backtest.py          # needs output/predictions.csv from step 1

# 5) Live +EV bets across sportsbooks (free key: https://the-odds-api.com)
export ODDS_API_KEY=your_key
python scripts/find_ev_bets.py --bankroll 1000 --books draftkings,fanduel,betmgm

# 6) Grade your bets and closing line value (log bets in bets.csv; template made on first run)
python scripts/track_bets.py

# 9) Touchdown research: does a usage model beat the simple model? does it beat the books?
python scripts/td_research.py --snaps          # red-zone/goal-line/target/snap shares, walk-forward 2022-2025
python scripts/td_research.py --snaps --lab    # + air yards/aDOT/WOPR, TD luck, team PROE/pace, Next Gen Stats...
python scripts/td_vs_market.py                 # model vs sportsbook prices on the same players (saved snapshots)
python scripts/kalshi_td.py                    # FREE: Kalshi's pre-kickoff TD prices for played games, then model vs Kalshi
python scripts/kalshi_td.py --live             # FREE: this week's Kalshi TD chances (the app's "Chance to score")
python scripts/kalshi_td.py --hours-before 48  # FREE: model vs Kalshi 48 hours out; does Kalshi's price move toward our model?
python scripts/fetch_historical_props.py --season 2024   # paid plan: whole seasons of TD odds (shows cost first)

# 8) Parlay checker (legs from different games; odds:fair probability)
python scripts/parlay.py -110:0.55 +150:0.42

# 7) Anytime-touchdown scorer props: cross-book consensus (+ optional nflverse TD model)
python scripts/td_props.py --books draftkings,fanduel --bankroll 500
python scripts/td_props.py --model --model-weight 0.3     # downloads recent play-by-play once
python scripts/td_model_check.py --seasons 2023 2024 2025  # is the TD model calibrated?
```

**Free Odds API plan (500 credits/month):** game lines cost markets x regions per call
(`find_ev_bets.py` default `us,eu` x 3 markets = 6 credits); TD props cost ~1 credit per game
(~16 per Sunday slate); listing games is free. Two game-line runs plus one props run a week is
about 30 credits, well inside the free plan. Every run saves a snapshot in `data/odds/`;
`--snapshot <file>` re-runs it for free.

The EV finder de-vigs the sharpest book available (Pinnacle when `--regions` includes `eu`,
else the cross-book median), turns each line into an implied margin/total using a
key-number-aware distribution (`nflpred/margins.py`), prices every side at every book, and sizes
bets at 1/4 Kelly capped at 2% of bankroll. `--model-weight 0.2 --picks output/picks_2026_wk15.csv`
blends in this project's own projection; the default 0 trusts the market, which the backtest favors.

No internet? Download `games.csv` from
https://github.com/nflverse/nfldata/raw/master/data/games.csv, then pass `--games path/to/games.csv`.

## What it does

| Step | Module | Notes |
|---|---|---|
| Data | `nflpred/data.py` | nflverse games (scores, closing spread/total/moneylines, rest, roof, weather, starting QBs). Optional play-by-play to build per-team-game EPA. Cached in `data/`. |
| Elo | `nflpred/elo.py` | 538-style Elo (K, home field, margin-of-victory multiplier, 1/3 preseason regression) + optional **QB-Elo**: each QB carries his own rating, so a backup starting automatically lowers the team. Parameters tuned on 2002-2009 only. |
| Ratings | `nflpred/ratings.py` | Weekly re-fit, time-decayed ridge ratings: points scored/allowed (gives projected score on its own) and opponent-adjusted EPA/play (overall, pass, rush, success rate); shrunk, recency-weighted QB EPA per dropback. |
| Features | `nflpred/features.py` | Home-minus-away: Elo, QB-Elo, QB change/rookie flags, power ratings, EPA, rest/bye/short week, travel distance, time-zone shift, west-coast-team-early-kickoff, division, playoff, wind, cold, dome, market line and no-vig probability. |
| Models | `nflpred/models.py` | `home`, `market`, `elo`, `qbelo`, `stats_lr` (logistic + ridge, no market), `stats_gbm`, `blend_lr` (stats + market inputs), `blend_w` (market/model weighted blend, weight learned out of sample). |
| Scores | `nflpred/scores.py` | Expected score = (total ± margin)/2; "realistic" scoreline snaps to common NFL scores (17, 20, 24, 27…) while keeping the predicted winner. |
| Backtest | `nflpred/backtest.py` | For each test season S: fit on 2002..S-1, predict S. Every model is scored on the same games. |

## Reading the backtest

`output/backtest_summary.csv`:
* `accuracy` – straight-up winner accuracy (ties excluded)
* `brier`, `log_loss` – probability quality (lower is better; these matter more than accuracy for confidence pools)
* `expected_acc_if_calibrated` – the accuracy a model *should* get if its probabilities were exactly right; for the market this is the practical ceiling (~66-67%)
* `margin_mae`, `total_mae`, `team_pts_mae` – score errors in points
* `ats_pct` – record against the closing spread (only meaningful for models that don't see the spread)

## Honest expectations

The closing betting line picks ~66-67% of winners over the long run, and the actual margin
varies around the line with a standard deviation of ~13.5 points. That randomness caps every
model. A good independent model gets ~63-66%; a market-anchored blend can match the market and
occasionally edge it by a fraction of a point. Claims of 70-75%+ over full seasons almost always
come from leakage (using stats from the game being predicted, end-of-season aggregates, or random
train/test splits instead of time-ordered ones).

## Layout

```
nflpred/      library (data, elo, ratings, features, models, scores, metrics, backtest,
              odds, margins, ev, props, td_model, td_features, td_lab, context, kalshi, weekly,
              parlay, suggest, ui)
app.py        point-and-click Streamlit app
scripts/      run_backtest.py, predict_week.py, betting_backtest.py, find_ev_bets.py, track_bets.py,
              td_props.py, td_model_check.py, parlay.py, td_research.py, td_vs_market.py,
              fetch_historical_props.py, feature_lab.py, feature_lab2.py, reddit_lab.py, edge_lab.py, kalshi_td.py,
              ui_preview.py (renders sample Matchups, ML Parlays and TD Parlays pages to output/ui_preview*.html)
tests/        make_synthetic.py, make_odds_snapshot.py, make_td_test_data.py (offline test data),
              test_leakage.py
data/         cached downloads
output/       backtest + weekly picks
```
