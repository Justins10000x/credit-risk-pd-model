"""Gradient boosting challenger, and tools to explain and compare models.

Gradient boosting builds many small decision trees one after another, each
correcting the errors of the ones before. Compared with the scorecard it can
learn two things on its own:

- curved effects (the scorecard gets these from WoE bins), and
- interactions: the effect of one feature depending on another. The scorecard
  adds up points feature by feature, so it cannot represent these at all.

Two controls keep it closer to something a bank could defend:

- Monotonic constraints: for features where credit logic gives a clear
  direction (a higher FICO must never raise the PD), the model is not allowed
  to go the other way.
- Explanations: TreeSHAP splits each prediction into one contribution per
  feature, in log-odds, that add up exactly to the prediction. LightGBM
  computes these itself (pred_contrib=True).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import assert_no_leakage

# +1: PD may only rise with the feature. -1: PD may only fall.
# Features not listed have no obvious direction and are left free.
MONOTONE_DIRECTIONS = {
    "loan_amnt": 1,
    "log_annual_inc": -1,
    "loan_to_income": 1,
    "net_new_debt_to_income": 1,
    "dti": 1,
    "fico": -1,
    "emp_length_years": -1,
    "credit_history_years": -1,
    "inq_last_6mths": 1,
    "delinq_2yrs": 1,
    "pub_rec": 1,
    "pub_rec_bankruptcies": 1,
    "revol_util": 1,
    "mort_acc": -1,
}

# Small trees, large leaves, slow learning: chosen on 2014 loans in
# notebook 06, where every sensible setting scored within 0.003 Gini.
DEFAULT_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 8,
    "min_child_samples": 1000,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "cat_smooth": 50,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
DEFAULT_ROUNDS = 784


class Challenger:
    def __init__(self, numeric: list[str], categorical: list[str], monotone: bool = True,
                 rounds: int = DEFAULT_ROUNDS, **params):
        assert_no_leakage(numeric + categorical)
        self.numeric, self.categorical = list(numeric), list(categorical)
        self.features = self.numeric + self.categorical
        self.rounds = rounds
        self.params = {**DEFAULT_PARAMS, **params}
        if monotone:
            self.params["monotone_constraints"] = [MONOTONE_DIRECTIONS.get(f, 0) for f in self.features]
            self.params["monotone_constraints_method"] = "advanced"

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """LightGBM handles missing values and categories itself. Category
        levels are fixed at training time; unseen ones become missing."""
        out = X[self.features].copy()
        for c in self.categorical:
            known = X[c].where(X[c].isin(self.levels_[c]))
            out[c] = pd.Categorical(known, categories=self.levels_[c])
        return out

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None,
            early_stopping: int = 100) -> "Challenger":
        """With a validation set, stop adding trees once its AUC stops improving."""
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in self.categorical}
        data = lgb.Dataset(self._prepare(X), np.asarray(y))
        if X_val is None:
            self.model_ = lgb.train(self.params, data, self.rounds)
        else:
            val = lgb.Dataset(self._prepare(X_val), np.asarray(y_val), reference=data)
            self.model_ = lgb.train({**self.params, "metric": "auc"}, data, self.rounds, valid_sets=[val],
                                    callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
        return self

    @property
    def trees_used(self) -> int:
        return self.model_.best_iteration if self.model_.best_iteration > 0 else self.model_.num_trees()

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._prepare(X))

    def contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """TreeSHAP contributions (log-odds of default) and the baseline.

        baseline + sum of a row's contributions = that loan's log-odds.
        Positive contributions push the PD up.
        """
        raw = self.model_.predict(self._prepare(X), pred_contrib=True)
        return pd.DataFrame(raw[:, :-1], index=X.index, columns=self.features), float(raw[0, -1])


def scorecard_contributions(scorecard, woe_X: pd.DataFrame, woe_reference: pd.DataFrame) -> pd.DataFrame:
    """The same kind of contributions for the scorecard, in the same units.

    For a model that adds up its features this is exact and needs no
    algorithm: coefficient x (this loan's WoE - average WoE).
    """
    f = scorecard.features
    return (woe_X[f] - woe_reference[f].mean()) * scorecard.coefs[f]


def reason_codes(contributions: pd.DataFrame, k: int = 3) -> np.ndarray:
    """For each loan, the k features that raise its PD the most, biggest first."""
    order = np.argsort(-contributions.to_numpy(), axis=1)[:, :k]
    return contributions.columns.to_numpy()[order]


def reason_agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """How often two sets of reason codes agree, loan by loan."""
    overlap = np.array([len(set(x) & set(y)) for x, y in zip(a, b)])
    return {"same top reason": float((a[:, 0] == b[:, 0]).mean()),
            "same set of reasons": float((overlap == a.shape[1]).mean()),
            "average overlap": float((overlap / a.shape[1]).mean())}
