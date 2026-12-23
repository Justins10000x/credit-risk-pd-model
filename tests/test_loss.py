import numpy as np
import pandas as pd
import pytest

from creditrisk.features import MODEL_FEATURES
from creditrisk.loss import (
    add_loss_columns, ead_rate, expected_loss, irb_capital, lgd_rate, retail_correlation,
)


@pytest.fixture
def loans():
    d = pd.DataFrame({
        "default": [1, 1, 0, 1],
        "funded_amnt": [10_000.0, 10_000.0, 5_000.0, 1_000.0],
        "total_rec_prncp": [4_000.0, 0.0, 5_000.0, 900.0],
        "recoveries": [700.0, 0.0, 0.0, 300.0],
        "collection_recovery_fee": [100.0, 0.0, 0.0, 0.0],
        "last_pymnt_d": ["Sep-2014", None, "Jan-2017", "Jan-2015"],
        "issue_date": pd.to_datetime(["2014-01-01"] * 4),
    })
    return add_loss_columns(d)


def test_one_loan_by_hand(loans):
    r = loans.iloc[0]
    assert r["ead"] == 6_000 and r["ead_factor"] == pytest.approx(0.6)
    assert r["loss"] == 5_400 and r["lgd"] == pytest.approx(0.9)
    assert r["months_to_default"] == 12  # last paid in month 8


def test_edge_cases(loans):
    never_paid, repaid, over_recovered = loans.iloc[1], loans.iloc[2], loans.iloc[3]
    assert never_paid["lgd"] == 1 and never_paid["months_to_default"] == 4
    assert repaid["loss"] == 0 and np.isnan(repaid["lgd"]) and np.isnan(repaid["ead"])
    assert over_recovered["lgd"] == 0 and over_recovered["loss"] == 0


def test_components_multiply_back_to_the_dollar_loss(loans):
    bad = loans[loans["default"] == 1]
    share_defaulted = bad["funded_amnt"].sum() / loans["funded_amnt"].sum()
    el = expected_loss(share_defaulted, ead_rate(bad), lgd_rate(bad), loans["funded_amnt"]).sum()
    assert el == pytest.approx(loans["loss"].sum())


def test_basel_formula():
    # Correlation limits set by the Basel framework
    assert retail_correlation(0.0) == pytest.approx(0.16)
    assert retail_correlation(1.0) == pytest.approx(0.03)
    # Published illustrative risk weights, other retail, LGD 45%
    for p, risk_weight in [(0.0025, 0.2115), (0.01, 0.4577), (0.05, 0.6642)]:
        assert irb_capital(p, 0.45) * 12.5 == pytest.approx(risk_weight, abs=0.0002)


def test_loss_columns_are_never_model_features():
    assert not {"ead", "ead_factor", "lgd", "loss", "months_to_default"} & set(MODEL_FEATURES)
