import numpy as np
import pandas as pd
import pytest

from creditrisk.challenger import Challenger, reason_agreement, reason_codes, scorecard_contributions
from creditrisk.evaluation import approval_table, compare_gini, gini
from creditrisk.features import add_net_new_debt
from creditrisk.scorecard import Scorecard
from creditrisk.woe import WoEBinner


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    n = 8_000
    d = pd.DataFrame({
        "fico": rng.uniform(660, 850, n),
        "dti": rng.uniform(0, 40, n),
        "purpose": rng.choice(["car", "credit_card"], n),
    })
    logit = -1.5 - 0.02 * (d["fico"] - 750) + 0.04 * (d["dti"] - 20) + 0.5 * (d["purpose"] == "car")
    d["default"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    d.loc[rng.uniform(size=n) < 0.05, "dti"] = np.nan
    return d


@pytest.fixture(scope="module")
def model(toy):
    return Challenger(["fico", "dti"], ["purpose"], rounds=80, min_child_samples=100).fit(toy, toy["default"])


def test_contributions_add_up_to_the_prediction(toy, model):
    values, baseline = model.contributions(toy.head(200))
    rebuilt = 1 / (1 + np.exp(-(baseline + values.sum(axis=1))))
    assert np.allclose(rebuilt, model.predict_pd(toy.head(200)))


def test_monotonic_constraint_holds_for_everyone(toy, model):
    people = toy.head(200)
    pds = np.array([model.predict_pd(people.assign(fico=f)) for f in range(660, 851, 10)])
    assert (np.diff(pds, axis=0) <= 1e-12).all(), "a higher FICO must never raise the PD"


def test_challenger_refuses_leakage():
    with pytest.raises(ValueError):
        Challenger(["fico", "recoveries"], [])


def test_unseen_category_does_not_crash(toy, model):
    pd_hat = model.predict_pd(toy.head(3).assign(purpose="spaceship"))
    assert ((pd_hat > 0) & (pd_hat < 1)).all()


def test_scorecard_contributions_explain_the_log_odds(toy):
    b = WoEBinner().fit(toy, toy["default"], ["fico", "dti"], ["purpose"])
    w = b.transform(toy)
    card = Scorecard(b).fit(w, toy["default"], ["fico", "dti", "purpose"])
    c = scorecard_contributions(card, w, w)
    z = card.log_odds_default(w)
    assert np.allclose(c.sum(axis=1) + z.mean(), z)


def test_reason_codes_and_agreement():
    c = pd.DataFrame({"a": [0.5, -1.0], "b": [0.1, 0.3], "c": [0.2, 0.2]})
    codes = reason_codes(c, k=2)
    assert codes.tolist() == [["a", "c"], ["b", "c"]]
    same = reason_agreement(codes, codes)
    assert set(same.values()) == {1.0}


def test_compare_gini_matches_bootstrap():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.3, 2_000)
    a = y + rng.normal(0, 2.0, 2_000)
    b = y + rng.normal(0, 1.5, 2_000)
    result = compare_gini(y, a, b)
    assert result["gini_a"] == pytest.approx(gini(y, a))
    assert result["difference"] == pytest.approx(gini(y, b) - gini(y, a))
    draws = []
    for _ in range(400):
        i = rng.integers(0, len(y), len(y))
        draws.append(gini(y[i], b[i]) - gini(y[i], a[i]))
    assert result["std_error"] == pytest.approx(np.std(draws), rel=0.15)


def test_approval_table_handles_ties():
    y = np.array([0, 0, 1, 1])
    t = approval_table(y, {"perfect": [1, 2, 3, 4], "useless": [1, 1, 1, 1]}, approval_rates=(0.5, 1.0))
    assert t.loc[0.5, "perfect"] == 0
    assert t.loc[0.5, "useless"] == pytest.approx(0.5)
    assert (t.loc[1.0] == 0.5).all()


def test_net_new_debt():
    d = pd.DataFrame({"loan_amnt": [10_000, 10_000, 5_000], "revol_bal": [10_000, 4_000, 0], "annual_inc": [50_000, 60_000, 0]})
    out = add_net_new_debt(d)["net_new_debt_to_income"]
    assert out.iloc[0] == 0
    assert out.iloc[1] == pytest.approx(0.1)
    assert np.isnan(out.iloc[2])
