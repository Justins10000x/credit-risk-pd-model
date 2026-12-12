import numpy as np
import pandas as pd
import pytest

from creditrisk.scorecard import Scorecard, select_features
from creditrisk.stability import psi_from_shares, score_psi
from creditrisk.woe import MISSING, OTHER, WoEBinner, woe_table


@pytest.fixture
def toy():
    """Risk falls as x rises; category 'b' is risky; some x missing."""
    rng = np.random.default_rng(0)
    n = 20_000
    x = rng.uniform(0, 100, n)
    cat = rng.choice(["a", "b", "c", "rare"], n, p=[0.5, 0.3, 0.195, 0.005])
    logit = -1.0 - 0.03 * (x - 50) + 0.8 * (cat == "b")
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    x[rng.uniform(size=n) < 0.05] = np.nan
    return pd.DataFrame({"x": x, "cat": cat, "default": y})


def test_woe_formula_matches_hand_calculation():
    bins = pd.Series(["lo", "lo", "lo", "hi", "hi", "hi"])
    y = pd.Series([1, 1, 0, 0, 0, 1])
    t = woe_table(bins, y)
    # goods: lo 1, hi 2 (of 3); bads: lo 2, hi 1 (of 3); smoothing adds 0.5
    expected_lo = np.log(((1 + 0.5) / 3) / ((2 + 0.5) / 3))
    assert t.loc["lo", "woe"] == pytest.approx(expected_lo)
    assert (t["iv_contribution"] >= 0).all()


def test_numeric_bins_are_monotonic_and_respect_limits(toy):
    b = WoEBinner(max_bins=6, min_bin_share=0.05).fit(toy, toy["default"], ["x"], ["cat"])
    t = b.binnings_["x"].table
    rates = t.drop(index=MISSING)["default_rate"].to_numpy()
    assert np.all(np.diff(rates) <= 0), "risk should fall as x rises"
    assert len(t.drop(index=MISSING)) <= 6
    assert (t.drop(index=MISSING)["share_of_loans"] >= 0.05).all()
    assert MISSING in t.index


def test_rare_categories_are_pooled_and_unseen_get_zero_woe(toy):
    b = WoEBinner(min_category_share=0.01).fit(toy, toy["default"], ["x"], ["cat"])
    fb = b.binnings_["cat"]
    assert fb.groups["rare"] == OTHER
    assert fb.transform(pd.Series(["never_seen_before"])).iloc[0] == pytest.approx(
        fb.woe_map.get(OTHER, 0.0))
    assert b.binnings_["cat"].table.loc["b", "woe"] < 0  # the risky category


def test_scorecard_points_add_up_to_score(toy):
    b = WoEBinner().fit(toy, toy["default"], ["x"], ["cat"])
    W = b.transform(toy)
    feats, _ = select_features(b.iv_table()["iv"], W, min_iv=0.0)
    sc = Scorecard(b).fit(W, toy["default"], feats)
    assert (sc.coefs < 0).all()
    exact = sc.score(W.head(500))
    from_points = sc.score_from_points(toy.head(500))
    assert np.abs(exact - from_points).max() <= 0.5 * len(feats) + 1e-9  # rounding only


def test_pdo_scaling():
    sc = Scorecard(binner=None, base_score=600, base_odds=50, pdo=20)
    sc.intercept_shift = 0.0
    # At 600 points the odds of repaying are 50:1, so PD = 1/51
    assert sc.pd_from_score(600) == pytest.approx(1 / 51)
    # 20 more points doubles the odds of repaying
    assert sc.pd_from_score(620) == pytest.approx(1 / 101)


def test_recalibration_hits_target_without_changing_ranking(toy):
    b = WoEBinner().fit(toy, toy["default"], ["x"], ["cat"])
    W = b.transform(toy)
    sc = Scorecard(b).fit(W, toy["default"], ["x", "cat"])
    before = sc.predict_pd(W)
    sc.recalibrate(W, target_rate=0.30)
    after = sc.predict_pd(W)
    assert after.mean() == pytest.approx(0.30, abs=1e-6)
    assert (np.argsort(before) == np.argsort(after)).all()


def test_psi():
    same = pd.Series({"a": 0.5, "b": 0.5})
    assert psi_from_shares(same, same) == pytest.approx(0.0)
    shifted = pd.Series({"a": 0.8, "b": 0.2})
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert psi_from_shares(same, shifted) == pytest.approx(expected)
    rng = np.random.default_rng(1)
    psi, _ = score_psi(rng.normal(0, 1, 50_000), rng.normal(0, 1, 50_000))
    assert psi < 0.01
