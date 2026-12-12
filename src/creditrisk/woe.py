"""Weight of Evidence (WoE) binning and Information Value (IV).

This is how retail credit scorecards are built:

1. Split each feature into a handful of bins ("coarse classing").
2. For each bin, compare its share of good loans with its share of bad ones:

       WoE = ln( % of all goods in the bin / % of all bads in the bin )

   WoE > 0: the bin is safer than average. WoE < 0: riskier than average.
3. Replace the raw value with its bin's WoE and fit logistic regression on
   those numbers.

Why bother instead of using raw values?
- Curved relationships become straight: each bin gets its own value, so the
  model no longer assumes a straight-line effect on the log-odds.
- Missing values get their own bin and their own WoE instead of being
  filled with a median.
- Outliers can't drag the model around: a huge income lands in the top bin.
- Every bin becomes a points value a credit officer can read.

Information Value summarises how much a feature separates goods from bads:

       IV = sum over bins of (% goods - % bads) * WoE

Common rule of thumb (Siddiqi): < 0.02 useless, 0.02-0.1 weak,
0.1-0.3 medium, 0.3-0.5 strong, > 0.5 suspiciously strong (check leakage).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING = "Missing"
OTHER = "Rare categories"
SMOOTHING = 0.5  # added to counts so an empty cell never gives log(0)


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious"


def woe_table(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Counts, default rate, WoE and IV contribution for each bin label."""
    df = pd.DataFrame({"bin": bins.to_numpy(), "bad": np.asarray(y)})
    t = df.groupby("bin", sort=False, observed=True)["bad"].agg(loans="size", bads="sum")
    t["goods"] = t["loans"] - t["bads"]
    total_goods, total_bads = t["goods"].sum(), t["bads"].sum()
    t["share_of_loans"] = t["loans"] / t["loans"].sum()
    t["default_rate"] = t["bads"] / t["loans"]
    dist_good = (t["goods"] + SMOOTHING) / total_goods
    dist_bad = (t["bads"] + SMOOTHING) / total_bads
    t["woe"] = np.log(dist_good / dist_bad)
    t["iv_contribution"] = (dist_good - dist_bad) * t["woe"]
    return t


@dataclass
class FeatureBinning:
    """The fitted bins for one feature."""

    name: str
    kind: str                                    # "numeric" or "categorical"
    edges: list[float] = field(default_factory=list)   # numeric: inner cut points
    groups: dict[str, str] = field(default_factory=dict)  # categorical: category -> bin
    table: pd.DataFrame | None = None

    @property
    def iv(self) -> float:
        return float(self.table["iv_contribution"].sum())

    @property
    def woe_map(self) -> dict[str, float]:
        return self.table["woe"].to_dict()

    def assign(self, x: pd.Series) -> pd.Series:
        """Map raw values to bin labels."""
        if self.kind == "numeric":
            return _numeric_labels(pd.to_numeric(x, errors="coerce"), self.edges)
        labels = x.astype("object").where(x.notna(), MISSING).map(
            lambda v: self.groups.get(v, OTHER if v != MISSING else MISSING)
        )
        return labels

    def transform(self, x: pd.Series) -> pd.Series:
        """Map raw values to WoE. Unseen bins get 0 (= average risk)."""
        return self.assign(x).map(self.woe_map).fillna(0.0).astype(float)


def _interval_label(lo: float, hi: float) -> str:
    def fmt(v):
        if np.isinf(v):
            return "-inf" if v < 0 else "inf"
        return f"{v:.4g}"
    return f"[{fmt(lo)}, {fmt(hi)})"


def _numeric_labels(x: pd.Series, edges: list[float]) -> pd.Series:
    bounds = [-np.inf, *edges, np.inf]
    labels = [_interval_label(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])]
    idx = np.searchsorted(np.asarray(edges, dtype=float), x.to_numpy(dtype=float), side="right")
    out = pd.Series(np.asarray(labels, dtype=object)[np.clip(idx, 0, len(labels) - 1)], index=x.index)
    out[x.isna()] = MISSING
    return out


class WoEBinner:
    """Fit WoE bins for many features, then transform data to WoE values.

    Numeric features:
      - fine classing: up to `n_fine` quantile bins
      - merge neighbours until the default rate moves in one direction only
        (monotonic), so the effect has a clear business story
      - merge bins holding less than `min_bin_share` of loans
      - merge the most similar neighbours until at most `max_bins` remain
      - missing values: their own bin

    Categorical features:
      - categories under `min_category_share` are pooled into "Rare categories"
      - missing values: their own bin
    """

    def __init__(self, n_fine: int = 20, min_bin_share: float = 0.05,
                 max_bins: int = 8, monotonic: bool = True, min_category_share: float = 0.01):
        self.n_fine = n_fine
        self.min_category_share = min_category_share
        self.min_bin_share = min_bin_share
        self.max_bins = max_bins
        self.monotonic = monotonic
        self.binnings_: dict[str, FeatureBinning] = {}

    # ---------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str]) -> "WoEBinner":
        y = pd.Series(np.asarray(y), index=X.index)
        for col in numeric:
            self.binnings_[col] = self._fit_numeric(X[col], y, col)
        for col in categorical:
            self.binnings_[col] = self._fit_categorical(X[col], y, col)
        return self

    def _fit_numeric(self, x: pd.Series, y: pd.Series, name: str) -> FeatureBinning:
        x = pd.to_numeric(x, errors="coerce")
        present = x.notna()
        xv, yv = x[present].to_numpy(dtype=float), y[present].to_numpy()
        n_total = len(x)

        # 1. Fine classing on quantiles (unique edges only: discrete features
        #    like number of enquiries have few distinct values)
        qs = np.unique(np.quantile(xv, np.linspace(0, 1, self.n_fine + 1)[1:-1]))
        edges = list(qs)

        # Bin stats as lists we can merge: [n, bads] per bin
        def stats(edges_):
            idx = np.searchsorted(np.asarray(edges_), xv, side="right")
            n = np.bincount(idx, minlength=len(edges_) + 1)
            b = np.bincount(idx, weights=yv, minlength=len(edges_) + 1)
            return n.astype(float), b.astype(float)

        n, b = stats(edges)

        def merge(i):
            """Merge bin i with bin i+1 (removes edge i)."""
            nonlocal edges, n, b
            del edges[i]
            n = np.concatenate([n[:i], [n[i] + n[i + 1]], n[i + 2:]])
            b = np.concatenate([b[:i], [b[i] + b[i + 1]], b[i + 2:]])

        # Empty bins can appear when many values are tied (e.g. lots of 0s)
        while len(n) > 1 and (n == 0).any():
            i = int(np.argmax(n == 0))
            merge(i if i < len(n) - 1 else i - 1)

        # 2. Monotonic default rate: decide the direction from the overall
        #    trend, then merge any neighbours that go against it
        if self.monotonic and len(n) > 1:
            rate = b / n
            trend = np.polyfit(np.arange(len(rate)), rate, 1, w=np.sqrt(n))[0]
            direction = 1.0 if trend >= 0 else -1.0
            changed = True
            while changed and len(n) > 1:
                changed = False
                rate = b / n
                for i in range(len(rate) - 1):
                    if (rate[i + 1] - rate[i]) * direction < 0:
                        merge(i)
                        changed = True
                        break

        # 3. Minimum bin size
        while len(n) > 1 and (n / n_total).min() < self.min_bin_share:
            i = int(np.argmin(n))
            rate = b / n
            if i == 0:
                j = 0
            elif i == len(n) - 1:
                j = i - 1
            else:  # merge with the neighbour whose default rate is closest
                j = i - 1 if abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1]) else i
            merge(j)

        # 4. At most max_bins: merge the most similar neighbours
        while len(n) > self.max_bins:
            rate = b / n
            merge(int(np.argmin(np.abs(np.diff(rate)))))

        binning = FeatureBinning(name=name, kind="numeric", edges=[float(e) for e in edges])
        binning.table = self._ordered_table(binning, x, y)
        return binning

    def _fit_categorical(self, x: pd.Series, y: pd.Series, name: str) -> FeatureBinning:
        x = x.astype("object").where(x.notna(), MISSING)
        share = x.value_counts(normalize=True)
        groups = {cat: (cat if (s >= self.min_category_share or cat == MISSING) else OTHER)
                  for cat, s in share.items()}
        binning = FeatureBinning(name=name, kind="categorical", groups=groups)
        binning.table = self._ordered_table(binning, x, y)
        return binning

    @staticmethod
    def _ordered_table(binning: FeatureBinning, x: pd.Series, y: pd.Series) -> pd.DataFrame:
        table = woe_table(binning.assign(x), y)
        if binning.kind == "numeric":
            bounds = [-np.inf, *binning.edges, np.inf]
            order = [_interval_label(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])] + [MISSING]
            table = table.reindex([o for o in order if o in table.index])
        else:
            table = table.sort_values("woe")
        table.index.name = binning.name
        return table

    # ---------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        features = features or list(self.binnings_)
        return pd.DataFrame({f: self.binnings_[f].transform(X[f]) for f in features}, index=X.index)

    def assign_bins(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        features = features or list(self.binnings_)
        return pd.DataFrame({f: self.binnings_[f].assign(X[f]) for f in features}, index=X.index)

    def iv_table(self) -> pd.DataFrame:
        t = pd.DataFrame({
            "iv": {f: b.iv for f, b in self.binnings_.items()},
            "bins": {f: len(b.table) for f, b in self.binnings_.items()},
        }).sort_values("iv", ascending=False)
        t["strength"] = t["iv"].map(iv_strength)
        t.index.name = "feature"
        return t
