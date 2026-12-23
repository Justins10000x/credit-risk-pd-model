"""From probability of default to money: EAD, LGD, expected loss and capital.

    Expected loss = PD x EAD x LGD

EAD (exposure at default): what the borrower still owes when they default.
    Here: amount lent minus principal repaid. We express it as a share of the
    original loan (the "EAD factor"), so it can be applied to new loans.

LGD (loss given default): the share of that exposure never recovered.
    Here: 1 - (recoveries - collection fees) / EAD.

Everything in this file uses columns that are only known after a loan has
run. They are used to measure losses, never as inputs to a PD model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import parse_month

# A loan counts as in default at 90 days past due. If the last payment came in
# month m, the first missed payment is month m+1 and 90 days past due is month
# m+4. So default within 12 months means the last payment was by month 8.
MONTHS_FROM_LAST_PAYMENT_TO_DEFAULT = 4


def add_loss_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ead, ead_factor, lgd, loss and default timing for defaulted loans.

    Loans that were repaid get loss = 0 and missing EAD/LGD.
    """
    out = df.copy()
    bad = out["default"] == 1
    ead = (out["funded_amnt"] - out["total_rec_prncp"]).clip(lower=0)
    net_recovery = out["recoveries"] - out["collection_recovery_fee"]

    out["ead"] = ead.where(bad)
    out["ead_factor"] = out["ead"] / out["funded_amnt"]
    # A handful of loans recovered more than was owed: LGD is floored at 0
    out["lgd"] = (1 - net_recovery / ead.where(ead > 0)).clip(0, 1).where(bad)
    out["loss"] = (ead - net_recovery).clip(lower=0).where(bad, 0.0)

    last = parse_month(out["last_pymnt_d"])
    months = (last.dt.year - out["issue_date"].dt.year) * 12 + last.dt.month - out["issue_date"].dt.month
    out["months_to_default"] = (months.fillna(0) + MONTHS_FROM_LAST_PAYMENT_TO_DEFAULT).where(bad)
    return out


def ead_rate(defaults: pd.DataFrame) -> float:
    """Pooled EAD factor: total owed at default / total originally lent."""
    return float(defaults["ead"].sum() / defaults["funded_amnt"].sum())


def lgd_rate(defaults: pd.DataFrame) -> float:
    """Pooled LGD: total lost / total owed at default. Weighting by money is
    what makes PD x EAD x LGD add up to the portfolio's dollar loss."""
    return float(defaults["loss"].sum() / defaults["ead"].sum())


def expected_loss(pd_hat, ead_factor, lgd, amount) -> np.ndarray:
    return np.asarray(pd_hat) * np.asarray(ead_factor) * np.asarray(lgd) * np.asarray(amount)


def retail_correlation(pd_12m) -> np.ndarray:
    """Basel asset correlation for 'other retail' loans: 16% for the safest
    borrowers falling to 3% for the riskiest."""
    w = (1 - np.exp(-35 * np.asarray(pd_12m, dtype=float))) / (1 - np.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)


def stressed_pd(pd_12m, confidence: float = 0.999) -> np.ndarray:
    """12-month default rate in a 1-in-1,000 bad year, by the Basel formula."""
    p = np.asarray(pd_12m, dtype=float)
    r = retail_correlation(p)
    return norm.cdf((norm.ppf(p) + np.sqrt(r) * norm.ppf(confidence)) / np.sqrt(1 - r))


def irb_capital(pd_12m, lgd) -> np.ndarray:
    """Basel IRB capital for 'other retail', as a share of exposure.

    K = LGD x (stressed PD - PD): the loss in a 1-in-1,000 year, minus the
    expected loss that pricing and provisions should already cover.
    Risk-weighted assets = K x 12.5 x exposure.
    """
    return np.asarray(lgd) * (stressed_pd(pd_12m) - np.asarray(pd_12m))
