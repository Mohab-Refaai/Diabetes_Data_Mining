"""Classification models built as leakage-safe pipelines.

Each model is  Pipeline[ impute (train-fit) -> scale (train-fit) -> classifier ].
Hyperparameters are tuned with stratified K-fold cross-validation on the
TRAINING split only; the test split is scored once at the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .preprocessing import choose_imputation_strategy, make_preprocessor

RS = C.RANDOM_STATE


class ProbabilitySVC(SVC):
    """RBF SVM whose predicted class is derived from its probability (p >= 0.5).

    Plain SVC.predict() uses the class-weighted decision function, while
    predict_proba() comes from a separate internal Platt calibration, so the
    two can disagree (e.g. class 'Diabetic' with p = 0.40).  Thresholding the
    probability keeps class, probability and risk band consistent everywhere
    (CV, test metrics, GUI).
    """

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

# name -> (factory, default scaling, CV grid)
# class_weight="balanced" re-weights the minority (diabetic) class; KNN has no
# such option, so its imbalance handling is the distance-weighted vote only.
MODEL_SPECS = {
    "Logistic Regression": (
        lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RS),
        "standard",
        {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    ),
    "KNN": (
        lambda: KNeighborsClassifier(),
        "standard",
        {"clf__n_neighbors": [5, 9, 15, 21, 31], "clf__weights": ["uniform", "distance"]},
    ),
    "Decision Tree": (
        lambda: DecisionTreeClassifier(class_weight="balanced", random_state=RS),
        "none",
        {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [5, 10, 20]},
    ),
    "Random Forest": (
        lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=RS, n_jobs=-1),
        "none",
        {"clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [1, 5, 10],
         "clf__max_features": ["sqrt", 0.5]},
    ),
    "SVM": (
        lambda: ProbabilitySVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RS),
        "standard",
        {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01, 0.1]},
    ),
}
MODEL_NAMES = list(MODEL_SPECS)

# Parameters exposed in the GUI (name -> (kind, default, options/range)).
GUI_PARAMS = {
    "Logistic Regression": {"C": ("float", 1.0, (0.001, 100.0))},
    "KNN": {"n_neighbors": ("int", 15, (1, 75)), "weights": ("choice", "distance", ["uniform", "distance"])},
    "Decision Tree": {"max_depth": ("int", 5, (1, 20)), "min_samples_leaf": ("int", 10, (1, 50))},
    "Random Forest": {"n_estimators": ("int", 300, (50, 1000)), "max_depth": ("int", 6, (1, 30)),
                      "min_samples_leaf": ("int", 5, (1, 50))},
    "SVM": {"C": ("float", 1.0, (0.01, 100.0)), "gamma": ("choice", "scale", ["scale", 0.01, 0.1, 1.0])},
}


def build_pipeline(name: str, X_train: pd.DataFrame, scaling: str | None = None,
                   params: dict | None = None) -> Pipeline:
    """Build an unfitted pipeline.  Imputation strategy is chosen from X_train."""
    factory, default_scaling, _ = MODEL_SPECS[name]
    strategies = choose_imputation_strategy(X_train)
    pipe = Pipeline([
        ("prep", make_preprocessor(strategies, scaling or default_scaling)),
        ("clf", factory()),
    ])
    if params:
        pipe.set_params(**{(k if k.startswith("clf__") else f"clf__{k}"): v for k, v in params.items()})
    return pipe


def cv_splitter(folds: int = C.CV_FOLDS):
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=RS)


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline
    best_params: dict
    cv_auc_mean: float
    cv_auc_std: float
    scaling: str


def tune_model(name: str, X_train, y_train, scaling: str | None = None,
               scoring: str = "roc_auc", folds: int = C.CV_FOLDS) -> TrainedModel:
    """Grid-search the model's key hyperparameters with stratified CV."""
    _, default_scaling, grid = MODEL_SPECS[name]
    scaling = scaling or default_scaling
    gs = GridSearchCV(build_pipeline(name, X_train, scaling), grid, scoring=scoring,
                      cv=cv_splitter(folds), n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    return TrainedModel(name, gs.best_estimator_,
                        {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                        float(gs.cv_results_["mean_test_score"][i]),
                        float(gs.cv_results_["std_test_score"][i]), scaling)


def tune_all(X_train, y_train, names: list[str] | None = None) -> dict[str, TrainedModel]:
    return {n: tune_model(n, X_train, y_train) for n in (names or MODEL_NAMES)}


def baseline_model(X_train, y_train) -> Pipeline:
    """Majority-class baseline - every real model must beat this."""
    pipe = Pipeline([("prep", make_preprocessor(choose_imputation_strategy(X_train), "none")),
                     ("clf", DummyClassifier(strategy="most_frequent"))])
    return pipe.fit(X_train, y_train)


def fit_model(name: str, X_train, y_train, scaling: str | None = None,
              params: dict | None = None) -> Pipeline:
    """Fit one model with user-chosen parameters (used by the GUI)."""
    return build_pipeline(name, X_train, scaling, params).fit(X_train, y_train)


def scaling_comparison(X_train, y_train, best: dict[str, TrainedModel],
                       scalings=("none", "standard", "minmax")) -> pd.DataFrame:
    """CV metrics for each model under each scaler, using its tuned params."""
    rows = []
    for name, tm in best.items():
        for s in scalings:
            pipe = build_pipeline(name, X_train, s, tm.best_params)
            cv = cross_validate(pipe, X_train, y_train, cv=cv_splitter(),
                                scoring=["roc_auc", "recall", "f1", "accuracy"], n_jobs=-1)
            rows.append({"model": name, "scaling": s,
                         "cv_auc": cv["test_roc_auc"].mean(), "cv_recall": cv["test_recall"].mean(),
                         "cv_f1": cv["test_f1"].mean(), "cv_accuracy": cv["test_accuracy"].mean()})
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------ risk bands
def risk_band(p: float) -> str:
    """Illustrative model-score band (NOT a clinical category)."""
    if p is None or np.isnan(p):
        return "N/A"
    for lo, hi, label in C.RISK_BANDS:
        if lo <= p < hi:
            return label
    return "High"


def predict_with_bands(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    X = X[C.FEATURES]
    pred = model.predict(X)
    out = X.copy()
    out["predicted_class"] = pred
    out["predicted_label"] = pd.Series(pred, index=X.index).map(C.CLASS_NAMES)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        out["model_probability"] = proba.round(4)
        out["risk_band"] = [risk_band(p) for p in proba]
    return out


# ------------------------------------------------------------ interpretation
def feature_importance(model: Pipeline) -> pd.Series | None:
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        return pd.Series(clf.feature_importances_, index=C.FEATURES).sort_values(ascending=False)
    return None


def logistic_coefficients(model: Pipeline) -> pd.DataFrame | None:
    clf = model.named_steps["clf"]
    if not isinstance(clf, LogisticRegression):
        return None
    coef = pd.Series(clf.coef_[0], index=C.FEATURES)
    return pd.DataFrame({"coefficient": coef, "odds_ratio_per_1sd": np.exp(coef)}) \
        .sort_values("coefficient", key=np.abs, ascending=False)


# ------------------------------------------------------------ persistence
def save_model(model: Pipeline, name: str) -> str:
    C.MODELS.mkdir(parents=True, exist_ok=True)
    path = C.MODELS / f"{name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, path)
    return str(path)


def load_model(name: str) -> Pipeline:
    return joblib.load(C.MODELS / f"{name.lower().replace(' ', '_')}.joblib")
