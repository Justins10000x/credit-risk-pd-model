"""Population Stability Index (PSI): has the population shifted?

A model is built on one population and used on later ones. PSI compares the
distribution of something (the score, or one feature) between a reference
period ("expected") and a later period ("actual"):

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)

Industry rule of thumb:
    < 0.10   stable
    0.10-0.25  some shift: investigate
    > 0.25   significant shift: the model may need recalibrating or rebuilding

PSI on the score is called population stability; PSI on a single feature is
often called a characteristic stability index (CSI). Neither needs outcomes,
which is why banks can run them monthly, long before defaults are known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def psi_from_shares(expected: pd.Series, actual: pd.Series) -> float:
    e, a = expected.align(actual, fill_value=0)
    e, a = e.clip(lower=EPS), a.clip(lower=EPS)
    return float(((a - e) * np.log(a / e)).sum())


def psi_table(expected_bins: pd.Series, actual_bins: pd.Series) -> pd.DataFrame:
    e = expected_bins.value_counts(normalize=True)
    a = actual_bins.value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)
    t = pd.DataFrame({"expected_share": e, "actual_share": a})
    t["psi_contribution"] = (t["actual_share"].clip(lower=EPS) - t["expected_share"].clip(lower=EPS)) * np.log(
        t["actual_share"].clip(lower=EPS) / t["expected_share"].clip(lower=EPS))
    return t


def score_psi(expected_score, actual_score, n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    """PSI of a continuous score, using deciles of the reference period as bins."""
    expected_score = np.asarray(expected_score)
    actual_score = np.asarray(actual_score)
    edges = np.unique(np.quantile(expected_score, np.linspace(0, 1, n_bins + 1)[1:-1]))
    e_bins = pd.Series(np.searchsorted(edges, expected_score, side="right"))
    a_bins = pd.Series(np.searchsorted(edges, actual_score, side="right"))
    table = psi_table(e_bins, a_bins).sort_index()
    bounds = [-np.inf, *edges, np.inf]
    table.index = [f"[{lo:.0f}, {hi:.0f})" for lo, hi in zip(bounds[:-1], bounds[1:])][: len(table)]
    table.index.name = "score_band"
    return float(table["psi_contribution"].sum()), table


def stability_label(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "investigate"
    return "significant shift"


def characteristic_stability(expected_bins: pd.DataFrame, actual_bins: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, using its WoE bins."""
    rows = {f: psi_from_shares(expected_bins[f].value_counts(normalize=True),
                               actual_bins[f].value_counts(normalize=True))
            for f in expected_bins.columns}
    t = pd.Series(rows, name="psi").sort_values(ascending=False).to_frame()
    t["status"] = t["psi"].map(stability_label)
    t.index.name = "feature"
    return t
