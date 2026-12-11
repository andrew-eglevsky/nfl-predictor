"""Prediction models. Each model returns, per game: home win probability `p`,
expected home margin `margin`, and expected total points `total` (NaN if it has none).

Model menu (from simplest to most informed):
    home        always pick the home team
    market      closing moneyline (no-vig) / spread / total  <- the benchmark to beat
    elo         538-style Elo
    qbelo       Elo with a quarterback component
    stats_lr    logistic + ridge on all non-market features
    stats_gbm   gradient boosting on all non-market features
    blend_lr    stats_lr features + market spread/total as inputs
    blend_w     weighted average of market and stats_lr margins/totals (weight fit on history)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_STATS = ["qbelo_elo_spread", "elo_spread", "sr_margin", "sr_net_diff", "qb_elo_diff",
              "qb_change_diff", "qb_rookie_diff", "rest_diff", "home_bye", "away_bye",
              "home_short", "away_short", "travel_1000km", "tz_shift", "west_early_east",
              "neutral", "div_game", "playoff"]
EPA_STATS = ["epa_net_diff", "pass_epa_net_diff", "rush_epa_net_diff", "success_net_diff",
             "qb_epa_diff"]
ADVANCED_STATS = ["early_epa_net_diff", "explosive_net_diff", "turnover_net_diff", "cpoe_net_diff",
                  "proe_net_diff", "ppd_net_diff", "neutral_epa_net_diff"]
TOTAL_STATS = ["sr_total", "epa_off_sum", "wind", "cold", "indoors", "div_game", "playoff",
               "season_c"]


def _cols(df, cols):
    return [c for c in cols if c in df.columns and df[c].notna().mean() > 0.5]


def _X(df, cols, fill=True):
    X = df[cols].astype(float)
    return X.fillna(0.0) if fill else X


def _decided(df):
    return df["played"] & (df["result"] != 0)


class BaseModel:
    name = "base"
    uses_market = False

    def fit(self, train: pd.DataFrame):
        r = train.loc[train["played"], "result"]
        self.sd = float(np.std(r - r.mean())) if len(r) > 50 else 13.5
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class HomeModel(BaseModel):
    name = "home"

    def fit(self, train):
        d = train[_decided(train)]
        self.p = float((d["result"] > 0).mean())
        self.m = float(train.loc[train["played"], "result"].mean())
        self.t = float(train.loc[train["played"], "total"].tail(1000).mean())
        return self

    def predict(self, df):
        return pd.DataFrame({"p": np.where(df["neutral"] == 1, 0.5, self.p),
                             "margin": np.where(df["neutral"] == 1, 0.0, self.m),
                             "total": self.t}, index=df.index)


class MarketModel(BaseModel):
    name = "market"
    uses_market = True

    def fit(self, train):
        return self

    def predict(self, df):
        return pd.DataFrame({"p": df["mkt_prob"], "margin": df["mkt_spread"],
                             "total": df["mkt_total"]}, index=df.index)


class EloModel(BaseModel):
    def __init__(self, prefix=""):
        self.prefix = prefix
        self.name = "qbelo" if prefix else "elo"

    def fit(self, train):
        return self

    def predict(self, df):
        p = self.prefix
        return pd.DataFrame({"p": df[f"{p}elo_prob"], "margin": df[f"{p}elo_spread"],
                             "total": df.get("sr_total", np.nan)}, index=df.index)


class LinearModel(BaseModel):
    """Logistic regression (win) + ridge (margin) + ridge (total)."""

    def __init__(self, name="stats_lr", use_market=False, C=0.05, alpha=50.0):
        self.name, self.uses_market, self.C, self.alpha = name, use_market, C, alpha

    def _feature_sets(self, df):
        win = _cols(df, BASE_STATS + EPA_STATS)
        tot = _cols(df, TOTAL_STATS)
        if self.uses_market:
            win = win + ["mkt_spread"]
            tot = tot + ["mkt_total"]
        return win, tot

    def fit(self, train):
        super().fit(train)
        tr = train[train["played"]]
        if self.uses_market:
            tr = tr[tr["mkt_spread"].notna() & tr["mkt_total"].notna()]
        self.win_cols, self.tot_cols = self._feature_sets(tr)
        d = tr[tr["result"] != 0]
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.clf.fit(_X(d, self.win_cols), (d["result"] > 0).astype(int))
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.reg.fit(_X(tr, self.win_cols), tr["result"])
        self.treg = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.treg.fit(_X(tr, self.tot_cols), tr["total"])
        return self

    def predict(self, df):
        out = pd.DataFrame(index=df.index)
        out["p"] = self.clf.predict_proba(_X(df, self.win_cols))[:, 1]
        out["margin"] = self.reg.predict(_X(df, self.win_cols))
        out["total"] = self.treg.predict(_X(df, self.tot_cols))
        if self.uses_market:  # no line posted -> fall back to the stats model
            miss = df["mkt_spread"].isna() | df["mkt_total"].isna()
            if miss.any():
                fb = self.fallback.predict(df[miss])
                out.loc[miss, ["p", "margin", "total"]] = fb[["p", "margin", "total"]].to_numpy()
        return out


class GBMModel(BaseModel):
    name = "stats_gbm"

    def fit(self, train):
        super().fit(train)
        tr = train[train["played"]]
        self.win_cols = _cols(tr, BASE_STATS + EPA_STATS)
        self.tot_cols = _cols(tr, TOTAL_STATS)
        kw = dict(max_depth=3, learning_rate=0.03, max_iter=300, l2_regularization=1.0,
                  min_samples_leaf=40, random_state=0)
        d = tr[tr["result"] != 0]
        self.clf = HistGradientBoostingClassifier(**kw).fit(_X(d, self.win_cols, False),
                                                            (d["result"] > 0).astype(int))
        self.reg = HistGradientBoostingRegressor(**kw).fit(_X(tr, self.win_cols, False), tr["result"])
        self.treg = HistGradientBoostingRegressor(**kw).fit(_X(tr, self.tot_cols, False), tr["total"])
        return self

    def predict(self, df):
        return pd.DataFrame({
            "p": self.clf.predict_proba(_X(df, self.win_cols, False))[:, 1],
            "margin": self.reg.predict(_X(df, self.win_cols, False)),
            "total": self.treg.predict(_X(df, self.tot_cols, False)),
        }, index=df.index)


class WeightedBlend(BaseModel):
    """margin = w*market + (1-w)*stats (w by least squares on training seasons, clipped to
    [0,1]); same for totals. p = Phi(margin / sd), sd = residual SD on training data.
    Training-season stats predictions are made out-of-sample by an inner walk-forward."""
    name = "blend_w"
    uses_market = True

    def __init__(self, stats_factory):
        self.stats_factory = stats_factory

    def fit(self, train):
        seasons = sorted(train["season"].unique())
        oos = []
        for s in seasons[3:]:  # inner walk-forward so weights reflect true OOS stats error
            inner = self.stats_factory().fit(train[train["season"] < s])
            te = train[(train["season"] == s) & train["played"]]
            pr = inner.predict(te)
            oos.append(pd.DataFrame({"m_stats": pr["margin"], "t_stats": pr["total"],
                                     "m_mkt": te["mkt_spread"], "t_mkt": te["mkt_total"],
                                     "result": te["result"], "total": te["total"]}))
        o = pd.concat(oos).dropna()
        self.w_m = self._w(o["m_mkt"], o["m_stats"], o["result"])
        self.w_t = self._w(o["t_mkt"], o["t_stats"], o["total"])
        blend = self.w_m * o["m_mkt"] + (1 - self.w_m) * o["m_stats"]
        self.sd = float(np.std(o["result"] - blend))
        self.stats = self.stats_factory().fit(train)
        return self

    @staticmethod
    def _w(a, b, y):
        d = (a - b).to_numpy()
        w = float(np.dot(d, (y - b).to_numpy()) / max(np.dot(d, d), 1e-9))
        return min(max(w, 0.0), 1.0)

    def predict(self, df):
        s = self.stats.predict(df)
        m = (self.w_m * df["mkt_spread"] + (1 - self.w_m) * s["margin"]).fillna(s["margin"])
        t = (self.w_t * df["mkt_total"] + (1 - self.w_t) * s["total"]).fillna(s["total"])
        return pd.DataFrame({"p": norm.cdf(m / self.sd), "margin": m, "total": t}, index=df.index)


class BlendLinear(LinearModel):
    """stats_lr features + market spread/total as extra inputs. Falls back to stats_lr
    for games with no posted line."""

    def __init__(self):
        super().__init__("blend_lr", use_market=True)

    def fit(self, train):
        self.fallback = LinearModel("stats_lr").fit(train)
        return super().fit(train)


def default_models(include_gbm: bool = True) -> dict:
    """name -> zero-arg factory returning an unfitted model."""
    models = {
        "home": HomeModel,
        "market": MarketModel,
        "elo": lambda: EloModel(""),
        "qbelo": lambda: EloModel("qbelo_"),
        "stats_lr": lambda: LinearModel("stats_lr"),
        "blend_lr": BlendLinear,
        "blend_w": lambda: WeightedBlend(lambda: LinearModel("stats_lr")),
    }
    if include_gbm:
        models["stats_gbm"] = GBMModel
    return models
