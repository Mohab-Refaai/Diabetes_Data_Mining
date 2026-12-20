"""Univariate statistical outlier detection: Standard Deviation, IQR, Z-Score.

Every method works feature by feature and returns an `OutlierResult`:
  * cell_flags   - boolean DataFrame, True where a single value is unusual
  * record_flag  - True when a record has at least one flagged value
  * score        - one number per record (larger = more unusual) for ranking
                   and histograms
  * bounds       - per-feature lower/upper limits actually used

NaN values (e.g. unrecorded Insulin) are never flagged; they are missing,
not unusual.  An outlier is NOT a diabetic patient - these methods know
nothing about the Outcome label.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class OutlierResult:
    method: str
    threshold: float
    cell_flags: pd.DataFrame
    record_flag: pd.Series
    score: pd.Series
    score_threshold: float
    bounds: pd.DataFrame

    @property
    def n_flagged(self) -> int:
        return int(self.record_flag.sum())

    @property
    def pct_flagged(self) -> float:
        return round(100 * self.record_flag.mean(), 2)

    def per_feature_counts(self) -> pd.Series:
        return self.cell_flags.sum().astype(int)

    def flagged_records(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.loc[self.record_flag].copy()
        out.insert(0, "outlier_score", self.score[self.record_flag].round(3))
        out.insert(1, "flagged_features", self.cell_flags.loc[self.record_flag].apply(
            lambda r: ", ".join(r.index[r]), axis=1))
        return out.sort_values("outlier_score", ascending=False)


def _cols(df, cols):
    """Explicit columns, else the project features present, else all numeric columns."""
    if cols:
        return cols
    feats = [c for c in C.FEATURES if c in df.columns]
    return feats or list(df.select_dtypes("number").columns)


def std_method(df: pd.DataFrame, k: float = 2.0, cols: list[str] | None = None) -> OutlierResult:
    """Flag x outside [mean - k*sd, mean + k*sd] in the feature's own units.

    Concept: for a roughly normal variable ~95% of values lie within 2 sd and
    ~99.7% within 3 sd.  Mean and sd are themselves pulled by extremes.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    cols = _cols(df, cols)
    X = df[cols]
    mu, sd = X.mean(), X.std(ddof=1)
    lo, hi = mu - k * sd, mu + k * sd
    flags = (X.lt(lo) | X.gt(hi)) & X.notna()
    dev = (X.sub(mu).abs()).div(sd.replace(0, np.nan))
    score = dev.max(axis=1, skipna=True).fillna(0)
    bounds = pd.DataFrame({"mean": mu, "std": sd, "lower": lo, "upper": hi})
    return OutlierResult("Standard Deviation", k, flags, flags.any(axis=1), score, k, bounds)


def iqr_method(df: pd.DataFrame, k: float = 1.5, cols: list[str] | None = None) -> OutlierResult:
    """Tukey fences: flag x < Q1 - k*IQR or x > Q3 + k*IQR.

    Concept: quartiles are robust to extremes, so the fences are not dragged
    by the outliers they try to find.  Score = distance beyond the nearer
    fence in IQR units (0 inside the fences).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    cols = _cols(df, cols)
    X = df[cols]
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    flags = (X.lt(lo) | X.gt(hi)) & X.notna()
    below = (q1 - X).div(iqr.replace(0, np.nan))
    above = (X - q3).div(iqr.replace(0, np.nan))
    score = np.maximum(below, above).clip(lower=0).max(axis=1, skipna=True).fillna(0)
    bounds = pd.DataFrame({"Q1": q1, "Q3": q3, "IQR": iqr, "lower": lo, "upper": hi})
    # a record is flagged when its score exceeds k (i.e. it is beyond a fence)
    return OutlierResult("IQR", k, flags, flags.any(axis=1), score, k, bounds)


def zscore_method(df: pd.DataFrame, threshold: float = 3.0, cols: list[str] | None = None,
                  robust: bool = False) -> OutlierResult:
    """Flag |z| > threshold, z = (x - mean) / sd.

    With robust=True uses the modified z-score 0.6745*(x - median)/MAD
    (Iglewicz & Hoaglin), which resists the masking effect of extremes.
    Note: the classical z-score with threshold k is mathematically the same
    rule as the Standard Deviation method with the same k; here it is used as
    a per-cell score with a stricter default (3 vs 2).
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    cols = _cols(df, cols)
    X = df[cols]
    if robust:
        med = X.median()
        mad = (X - med).abs().median()
        z = 0.6745 * (X - med).div(mad.replace(0, np.nan))
        name = "Modified Z-Score"
        centre, spread = med, mad
    else:
        mu, sd = X.mean(), X.std(ddof=1)
        z = (X - mu).div(sd.replace(0, np.nan))
        name = "Z-Score"
        centre, spread = mu, sd
    flags = (z.abs() > threshold) & X.notna()
    score = z.abs().max(axis=1, skipna=True).fillna(0)
    if robust:
        lo, hi = centre - threshold * spread / 0.6745, centre + threshold * spread / 0.6745
    else:
        lo, hi = centre - threshold * spread, centre + threshold * spread
    bounds = pd.DataFrame({"centre": centre, "spread": spread, "lower": lo, "upper": hi})
    return OutlierResult(name, threshold, flags, flags.any(axis=1), score, threshold, bounds)


METHODS = {
    "Standard Deviation": (std_method, "k", 2.0),
    "IQR": (iqr_method, "k", 1.5),
    "Z-Score": (zscore_method, "threshold", 3.0),
}


def run_method(name: str, df: pd.DataFrame, threshold: float | None = None, **kw) -> OutlierResult:
    fn, arg, default = METHODS[name]
    return fn(df, **{arg: default if threshold is None else threshold}, **kw)


def compare_methods(df: pd.DataFrame, thresholds: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict]:
    """Run all three methods and build the comparison table."""
    thresholds = thresholds or {}
    results = {n: run_method(n, df, thresholds.get(n)) for n in METHODS}
    rows = []
    for n, r in results.items():
        row = {"method": n, "threshold": r.threshold, "flagged_records": r.n_flagged,
               "flagged_pct": r.pct_flagged, "flagged_cells": int(r.cell_flags.values.sum())}
        row.update({f"n_{c}": int(v) for c, v in r.per_feature_counts().items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    # pairwise agreement of record-level flags (Jaccard index)
    names = list(results)
    agree = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            fa, fb = results[a].record_flag, results[b].record_flag
            union = (fa | fb).sum()
            agree.loc[a, b] = round((fa & fb).sum() / union, 3) if union else 1.0
    results["_agreement"] = agree
    return table, results


def outcome_crosstab(result: OutlierResult, y: pd.Series) -> pd.DataFrame:
    """Exploratory only: diabetes prevalence among flagged vs not flagged."""
    t = pd.crosstab(result.record_flag.map({True: "Flagged", False: "Not flagged"}),
                    y.map(C.CLASS_NAMES))
    t["diabetic_rate_%"] = (100 * t.get("Diabetic", 0) / t.sum(axis=1)).round(1)
    return t
