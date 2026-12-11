"""nflpred: NFL game winner + score prediction with walk-forward backtesting.

Pipeline:
    data.load_games()            -> nflverse schedule/results/closing lines
    data.load_team_games()       -> optional per-team-game EPA stats from play-by-play
    features.build_features()    -> strictly pre-game features (Elo, QB-Elo, power ratings,
                                    score ratings, EPA ratings, rest, travel, weather, market)
    backtest.walk_forward()      -> season-by-season out-of-sample evaluation
    predict (scripts/predict_week.py) -> weekly picks, win prob, projected score
"""

__version__ = "1.21.1"
