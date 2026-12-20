"""Data loading, validation, cleaning and leakage-safe preprocessing.

Design rule: every *stateless* step (strip whitespace, convert impossible
zeros to NaN, drop exact duplicates) may run on the whole dataset.  Every
*stateful* step (imputer medians, scaler means) is fitted inside a scikit-learn
Pipeline on the training split only, so the test split never leaks into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from . import config as C


# ============================================================ loading
def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the Pima CSV.  Accepts the headed file or the header-less mirror."""
    path = Path(path) if path else C.RAW_CSV
    df = pd.read_csv(path)
    if not set(C.FEATURES).issubset(df.columns):
        # header-less mirror: first row is data, so re-read without a header
        df = pd.read_csv(path, header=None)
        if df.shape[1] == len(C.FEATURES) + 1:
            df.columns = C.FEATURES + [C.TARGET]
    return df


class SchemaError(ValueError):
    """Raised when an uploaded/loaded table cannot be used."""


def validate_schema(df: pd.DataFrame, require_target: bool = False) -> list[str]:
    """Check that required columns exist and are numeric.

    Returns a list of human-readable warnings; raises SchemaError for problems
    that make the data unusable.
    """
    warnings: list[str] = []
    if df is None or df.empty:
        raise SchemaError("The file is empty.")
    cols = [str(c).strip() for c in df.columns]
    missing = [f for f in C.FEATURES if f not in cols]
    if missing:
        raise SchemaError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected: " + ", ".join(C.FEATURES) + " (and optionally Outcome)."
        )
    if require_target and C.TARGET not in cols:
        raise SchemaError("This action needs the 'Outcome' column (0/1 labels).")
    tmp = df.copy()
    tmp.columns = cols
    for f in C.FEATURES + ([C.TARGET] if C.TARGET in cols else []):
        conv = pd.to_numeric(tmp[f], errors="coerce")
        bad = conv.isna() & tmp[f].notna()
        if bad.any():
            warnings.append(f"{f}: {int(bad.sum())} non-numeric value(s) will be treated as missing.")
    if C.TARGET in cols:
        y = pd.to_numeric(tmp[C.TARGET], errors="coerce").dropna()
        if not set(y.unique()).issubset({0, 1}):
            raise SchemaError("'Outcome' must contain only 0 and 1.")
    return warnings


# ============================================================ cleaning steps
def clean_inconsistent(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in headers/strings and coerce every column to numeric.

    The Pima data has no categorical columns, so 'normalising categories' is
    limited to trimming text; any non-numeric token becomes NaN.
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def zeros_to_nan(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Replace physiologically impossible zeros with NaN (stateless)."""
    cols = cols or C.ZERO_AS_MISSING
    out = df.copy()
    for c in cols:
        if c in out:
            out.loc[out[c] == 0, c] = np.nan
    return out


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage per column."""
    n = len(df)
    s = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_pct": (df.isnull().sum() / n * 100).round(2),
    })
    return s


def zero_summary(df: pd.DataFrame) -> pd.DataFrame:
    """How many zeros each column contains, and whether 0 is valid there."""
    rows = []
    for c in C.FEATURES:
        z = int((df[c] == 0).sum())
        rows.append({
            "feature": c, "zero_count": z, "zero_pct": round(z / len(df) * 100, 2),
            "zero_is_valid": c not in C.ZERO_AS_MISSING,
            "decision": "kept (valid value)" if c not in C.ZERO_AS_MISSING
            else ("converted to NaN, imputed" if z else "no zeros"),
        })
    return pd.DataFrame(rows)


def find_irrelevant_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Detect ID-like columns (unique integer per row / named id) and constants."""
    id_like, constant = [], []
    for c in df.columns:
        if c == C.TARGET:
            continue
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            constant.append(c)
        name_id = str(c).lower() in {"id", "patientid", "patient_id", "index", "unnamed: 0"}
        seq_id = (s.nunique() == len(s)) and pd.api.types.is_integer_dtype(s) and \
            s.is_monotonic_increasing
        if name_id or seq_id:
            id_like.append(c)
    return {"id_like": id_like, "constant": constant}


def remove_irrelevant(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    found = find_irrelevant_columns(df)
    drop = sorted(set(found["id_like"]) | set(found["constant"]))
    keep_extra = [c for c in df.columns if c not in C.FEATURES + [C.TARGET] and c not in drop]
    drop += keep_extra  # unknown extra columns are not part of the model schema
    return df.drop(columns=drop), drop


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    n_dup = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), n_dup


def plausibility_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count values outside broad physiological limits (impossible values)."""
    rows = []
    for c, (lo, hi) in C.PLAUSIBLE_RANGES.items():
        if c not in df:
            continue
        s = df[c].dropna()
        bad = s[(s < lo) | (s > hi)]
        rows.append({"feature": c, "lower_limit": lo, "upper_limit": hi,
                     "observed_min": s.min(), "observed_max": s.max(),
                     "n_implausible": int(len(bad))})
    return pd.DataFrame(rows)


def set_implausible_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c, (lo, hi) in C.PLAUSIBLE_RANGES.items():
        if c in out:
            out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
    return out


# ============================================================ imputation choice
def choose_imputation_strategy(df: pd.DataFrame, cols: list[str] | None = None,
                               skew_threshold: float = 0.5) -> dict[str, str]:
    """Mean for roughly symmetric features (|skew| < threshold), median otherwise.

    Call this on TRAINING data only when it feeds a supervised model.
    """
    cols = cols or C.FEATURES
    return {c: ("mean" if abs(df[c].dropna().skew()) < skew_threshold else "median")
            for c in cols}


def make_imputer(strategies: dict[str, str]) -> ColumnTransformer:
    mean_cols = [c for c, s in strategies.items() if s == "mean"]
    med_cols = [c for c, s in strategies.items() if s == "median"]
    parts = []
    if mean_cols:
        parts.append(("mean", SimpleImputer(strategy="mean"), mean_cols))
    if med_cols:
        parts.append(("median", SimpleImputer(strategy="median"), med_cols))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def make_scaler(scaling: str):
    scaling = (scaling or "none").lower()
    if scaling in ("standard", "standardscaler"):
        return StandardScaler()
    if scaling in ("minmax", "minmaxscaler"):
        return MinMaxScaler()
    if scaling in ("none", "passthrough", ""):
        # identity transformer (a literal "passthrough" as the last step makes a
        # nested Pipeline report itself as unfitted in scikit-learn >= 1.8)
        return FunctionTransformer(feature_names_out="one-to-one")
    raise ValueError(f"Unknown scaling '{scaling}'. Use none, standard or minmax.")


def make_preprocessor(strategies: dict[str, str], scaling: str = "standard") -> Pipeline:
    """Imputer -> optional scaler.  Reorders columns back to C.FEATURES."""
    return Pipeline([
        ("impute", make_imputer(strategies)),
        ("reorder", _Reorder(C.FEATURES)),
        ("scale", make_scaler(scaling)),
    ])


class _Reorder(BaseEstimator, TransformerMixin):
    """Tiny stateless transformer to restore the canonical column order."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.cols)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.cols, dtype=object)


# ============================================================ full cleaning run
@dataclass
class CleaningLog:
    n_raw: int = 0
    n_after_duplicates: int = 0
    n_duplicates: int = 0
    dropped_columns: list = field(default_factory=list)
    zero_table: pd.DataFrame | None = None
    missing_before: pd.DataFrame | None = None
    missing_after_zero_fix: pd.DataFrame | None = None
    plausibility: pd.DataFrame | None = None
    strategies: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningLog]:
    """Run every stateless cleaning step.  Returns data WITH NaNs (not imputed).

    Imputation is deliberately left out here: supervised models impute inside
    their pipeline (train-only fit); EDA/clustering call `impute_full`.
    """
    log = CleaningLog(n_raw=len(df_raw))
    df = clean_inconsistent(df_raw)
    log.missing_before = missing_summary(df)
    df, log.dropped_columns = remove_irrelevant(df)
    df, log.n_duplicates = remove_duplicates(df)
    log.n_after_duplicates = len(df)
    log.zero_table = zero_summary(df)
    df = zeros_to_nan(df)
    log.plausibility = plausibility_report(df)
    df = set_implausible_to_nan(df)
    if C.TARGET in df:
        df = df.dropna(subset=[C.TARGET])
        df[C.TARGET] = df[C.TARGET].astype(int)
    log.missing_after_zero_fix = missing_summary(df)
    df = df[[c for c in C.FEATURES + [C.TARGET] if c in df.columns]].reset_index(drop=True)
    return df, log


def impute_full(df: pd.DataFrame, strategies: dict[str, str] | None = None) -> pd.DataFrame:
    """Impute the whole table (used for EDA, outlier plots and clustering only)."""
    strategies = strategies or choose_imputation_strategy(df)
    imp = make_imputer(strategies)
    X = imp.fit_transform(df[C.FEATURES])[C.FEATURES]
    out = X.copy()
    if C.TARGET in df:
        out[C.TARGET] = df[C.TARGET].values
    return out


def split_xy(df: pd.DataFrame, test_size: float = C.TEST_SIZE,
             random_state: int = C.RANDOM_STATE):
    """Stratified train/test split on the cleaned (NaN-containing) table."""
    X = df[C.FEATURES]
    y = df[C.TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=random_state)


def scaled_versions(df_imputed: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Unscaled, StandardScaler and MinMaxScaler copies (for EDA / clustering).

    Unsupervised use only - supervised models scale inside their pipeline.
    """
    X = df_imputed[C.FEATURES]
    out = {"unscaled": X.copy()}
    out["standard"] = pd.DataFrame(StandardScaler().fit_transform(X), columns=C.FEATURES)
    out["minmax"] = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=C.FEATURES)
    return out
