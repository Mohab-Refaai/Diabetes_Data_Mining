"""Sanity tests for the core data-mining logic.  Run:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classification as M  # noqa: E402
from src import clustering as K  # noqa: E402
from src import config as C  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import outlier_detection as O  # noqa: E402
from src import preprocessing as P  # noqa: E402


@pytest.fixture(scope="module")
def data():
    raw = P.load_raw()
    df, log = P.clean_dataset(raw)
    return raw, df, log


def test_dataset_shape_and_labels(data):
    raw, df, _ = data
    assert raw.shape == (768, 9)
    assert raw[C.TARGET].value_counts().to_dict() == {0: 500, 1: 268}
    assert len(df) == 768  # no duplicates removed, no rows dropped


def test_zero_handling(data):
    raw, df, _ = data
    for c in C.ZERO_AS_MISSING:
        assert (df[c] == 0).sum() == 0
        assert df[c].isna().sum() == (raw[c] == 0).sum()
    # zero pregnancies is valid and must be kept
    assert (df["Pregnancies"] == 0).sum() == (raw["Pregnancies"] == 0).sum() == 111


def test_outlier_methods_match_definitions():
    x = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100.0]})
    q1, q3 = x.a.quantile([0.25, 0.75])
    iqr = O.iqr_method(x, k=1.5)
    assert iqr.record_flag.tolist() == ((x.a < q1 - 1.5 * (q3 - q1)) | (x.a > q3 + 1.5 * (q3 - q1))).tolist()
    z = (x.a - x.a.mean()) / x.a.std()
    assert O.zscore_method(x, 2.5).record_flag.tolist() == (z.abs() > 2.5).tolist()
    assert O.std_method(x, 2.5).record_flag.tolist() == (z.abs() > 2.5).tolist()
    # NaN is never flagged
    xn = pd.DataFrame({"a": [1, 2, np.nan, 3, 400.0]})
    assert not O.iqr_method(xn).record_flag.iloc[2]


def test_split_is_stratified_and_disjoint(data):
    _, df, _ = data
    Xtr, Xte, ytr, yte = P.split_xy(df)
    assert set(Xtr.index).isdisjoint(Xte.index)
    assert C.TARGET not in Xtr.columns
    assert abs(ytr.mean() - yte.mean()) < 0.01


def test_pipeline_fits_on_train_only(data):
    _, df, _ = data
    Xtr, Xte, ytr, yte = P.split_xy(df)
    m = M.fit_model("Logistic Regression", Xtr, ytr, "standard", {"C": 0.1})
    imputer = m.named_steps["prep"].named_steps["impute"]
    med = imputer.named_transformers_["median"]
    col = list(imputer.transformers_[1][2]).index("Insulin")
    assert med.statistics_[col] == pytest.approx(Xtr["Insulin"].median())   # train median, not full-data
    assert m.n_features_in_ == 8


def test_svm_class_matches_probability(data):
    _, df, _ = data
    Xtr, Xte, ytr, yte = P.split_xy(df)
    m = M.fit_model("SVM", Xtr, ytr, "standard", {"C": 1.0, "gamma": 0.01})
    p = m.predict_proba(Xte)[:, 1]
    assert (m.predict(Xte) == (p >= 0.5).astype(int)).all()


def test_risk_bands():
    assert [M.risk_band(p) for p in (0.0, 0.29, 0.30, 0.59, 0.60, 1.0)] == \
        ["Low", "Low", "Moderate", "Moderate", "High", "High"]


def test_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 1, 0])
    yp = np.array([1, 0, 0, 1, 1, 0])
    m = E.classification_metrics(y, yp)
    assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (2, 1, 2, 1)
    assert m["Precision"] == pytest.approx(2 / 3) and m["Recall"] == pytest.approx(2 / 3)


def test_clustering_excludes_outcome(data):
    _, df, _ = data
    imp = P.impute_full(df)
    X = K.prepare_matrix(imp, "standard")
    assert X.shape == (768, 8)
    lab, km = K.run_kmeans(X, 3)
    assert E.sse(X, lab) == pytest.approx(km.inertia_, rel=1e-6)


def test_schema_validation():
    with pytest.raises(P.SchemaError):
        P.validate_schema(pd.DataFrame({"Glucose": [1]}))
    bad_y = pd.DataFrame({f: [1] for f in C.FEATURES} | {"Outcome": [3]})
    with pytest.raises(P.SchemaError):
        P.validate_schema(bad_y)
