"""Points-based scorecard on top of WoE features.

Steps:
1. Pick features: Information Value at least `min_iv`, and drop one of any
   pair whose WoE values are highly correlated (keep the higher IV).
2. Fit logistic regression on the WoE values.
3. Check every coefficient has the expected sign. With WoE = ln(%good/%bad),
   a higher WoE means safer, so every coefficient (predicting default) should
   be negative. A positive one means the feature's effect flipped once other
   features were included, usually because of correlation, so it is removed.
4. Turn the model into points.

Points scaling (the industry convention):
    score = offset + factor * ln(odds of being good)
    factor = PDO / ln(2)    -> every PDO points, the odds of being good double
    offset chosen so that `base_score` corresponds to odds of `base_odds`:1

With the defaults, 600 points = 50:1 odds of repaying (about 2% PD), and
every 20 extra points doubles the odds of repaying.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from .woe import WoEBinner


def select_features(iv: pd.Series, woe_train: pd.DataFrame,
                    min_iv: float = 0.02, max_corr: float = 0.6) -> tuple[list[str], pd.DataFrame]:
    """Return kept features and a log explaining every decision."""
    log = []
    candidates = []
    for f, v in iv.sort_values(ascending=False).items():
        if v < min_iv:
            log.append((f, v, f"dropped: IV below {min_iv}"))
        else:
            candidates.append(f)
    kept: list[str] = []
    corr = woe_train[candidates].corr().abs()
    for f in candidates:  # highest IV first
        clash = [k for k in kept if corr.loc[f, k] > max_corr]
        if clash:
            log.append((f, iv[f], f"dropped: WoE correlation {corr.loc[f, clash[0]]:.2f} with {clash[0]} (higher IV)"))
        else:
            kept.append(f)
            log.append((f, iv[f], "kept"))
    return kept, pd.DataFrame(log, columns=["feature", "iv", "decision"]).set_index("feature")


class Scorecard:
    def __init__(self, binner: WoEBinner, base_score: float = 600, base_odds: float = 50,
                 pdo: float = 20, C: float = 1.0):
        self.binner = binner
        self.base_score, self.base_odds, self.pdo = base_score, base_odds, pdo
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)
        self.C = C
        self.features: list[str] = []
        self.dropped_for_sign: list[str] = []
        self.intercept_shift = 0.0  # set by recalibrate()

    # ------------------------------------------------------------- fitting
    def fit(self, woe_X: pd.DataFrame, y: pd.Series, features: list[str]) -> "Scorecard":
        features = list(features)
        while True:
            model = LogisticRegression(C=self.C, max_iter=1000).fit(woe_X[features], y)
            coefs = pd.Series(model.coef_.ravel(), index=features)
            wrong = coefs[coefs > 0]
            if wrong.empty:
                break
            worst = wrong.idxmax()
            self.dropped_for_sign.append(worst)
            features.remove(worst)
        self.model, self.features = model, features
        self.coefs = coefs
        self.intercept = float(model.intercept_[0])
        return self

    # ---------------------------------------------------------- predicting
    def log_odds_default(self, woe_X: pd.DataFrame) -> np.ndarray:
        z = self.intercept + woe_X[self.features].to_numpy() @ self.coefs.to_numpy()
        return z + self.intercept_shift

    def predict_pd(self, woe_X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.log_odds_default(woe_X)))

    def score(self, woe_X: pd.DataFrame) -> np.ndarray:
        """Continuous score (before recalibration: the score is the ranking tool;
        recalibration only changes the PD attached to each score)."""
        z = self.intercept + woe_X[self.features].to_numpy() @ self.coefs.to_numpy()
        return self.offset - self.factor * z

    def pd_from_score(self, score) -> np.ndarray:
        z = (self.offset - np.asarray(score, dtype=float)) / self.factor + self.intercept_shift
        return 1 / (1 + np.exp(-z))

    # ------------------------------------------------------------ points
    def points_table(self) -> pd.DataFrame:
        """Points for every bin of every feature. Score = sum of the points."""
        n = len(self.features)
        rows = []
        for f in self.features:
            table = self.binner.binnings_[f].table
            for bin_label, r in table.iterrows():
                pts = self.offset / n - self.factor * (self.coefs[f] * r["woe"] + self.intercept / n)
                rows.append({"feature": f, "bin": bin_label, "share_of_loans": r["share_of_loans"],
                             "default_rate": r["default_rate"], "woe": r["woe"], "points": pts})
        out = pd.DataFrame(rows)
        out["points"] = out["points"].round().astype(int)
        return out

    def score_from_points(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Score a raw application by adding up its points (what a branch system does)."""
        table = self.points_table().set_index(["feature", "bin"])["points"]
        bins = self.binner.assign_bins(X_raw, self.features)
        total = np.zeros(len(X_raw))
        for f in self.features:
            pts = table.loc[f]
            total += bins[f].map(pts).fillna(0).to_numpy()
        return total

    # ------------------------------------------------------- calibration
    def recalibrate(self, woe_X: pd.DataFrame, target_rate: float) -> float:
        """Shift the intercept so the average PD on `woe_X` equals `target_rate`.

        Ranking (and therefore Gini and the score) is unchanged: every loan's
        log-odds moves by the same amount. Only the PD level changes.
        """
        base = self.intercept + woe_X[self.features].to_numpy() @ self.coefs.to_numpy()
        self.intercept_shift = brentq(lambda d: np.mean(1 / (1 + np.exp(-(base + d)))) - target_rate, -5, 5)
        return self.intercept_shift
