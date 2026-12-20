"""Metrics for classifiers and clusterings, computed from actual predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve, silhouette_score)

from . import config as C


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "ROC_AUC": roc_auc_score(y_true, y_proba) if y_proba is not None and len(set(y_true)) > 1 else np.nan,
        "PR_AUC": average_precision_score(y_true, y_proba) if y_proba is not None else np.nan,
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
    return m


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "metrics": classification_metrics(y_test, y_pred, y_proba),
        "y_pred": y_pred, "y_proba": y_proba,
        "confusion": confusion_matrix(y_test, y_pred, labels=[0, 1]),
        "report": classification_report(y_test, y_pred, target_names=list(C.CLASS_NAMES.values()),
                                        output_dict=True, zero_division=0),
        "report_text": classification_report(y_test, y_pred, target_names=list(C.CLASS_NAMES.values()),
                                             zero_division=0),
    }


def comparison_table(evals: dict[str, dict], extra: dict[str, dict] | None = None) -> pd.DataFrame:
    rows = []
    for name, e in evals.items():
        r = {"Model": name, **e["metrics"]}
        if extra and name in extra:
            r.update(extra[name])
        rows.append(r)
    df = pd.DataFrame(rows).set_index("Model")
    return df


def curves(evals: dict[str, dict], y_test) -> dict[str, dict]:
    out = {}
    for name, e in evals.items():
        if e["y_proba"] is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, e["y_proba"])
        prec, rec, _ = precision_recall_curve(y_test, e["y_proba"])
        out[name] = {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec,
                     "auc": e["metrics"]["ROC_AUC"], "ap": e["metrics"]["PR_AUC"]}
    return out


def threshold_table(y_true, y_proba, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)) -> pd.DataFrame:
    """Precision/recall trade-off when the decision threshold moves."""
    rows = []
    for t in thresholds:
        pred = (np.asarray(y_proba) >= t).astype(int)
        m = classification_metrics(y_true, pred, y_proba)
        rows.append({"threshold": t, "Precision": m["Precision"], "Recall": m["Recall"],
                     "F1": m["F1"], "FN": m["FN"], "FP": m["FP"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ clustering
def sse(X: np.ndarray, labels: np.ndarray) -> float:
    """Within-cluster sum of squared distances to each cluster's centroid."""
    X = np.asarray(X, dtype=float)
    total = 0.0
    for k in np.unique(labels):
        pts = X[labels == k]
        total += ((pts - pts.mean(axis=0)) ** 2).sum()
    return float(total)


def clustering_metrics(X, labels) -> dict:
    n = len(np.unique(labels))
    return {"n_clusters": n, "SSE": sse(X, labels),
            "Silhouette": float(silhouette_score(X, labels)) if 1 < n < len(labels) else np.nan}


def agreement(labels_a, labels_b) -> float:
    return float(adjusted_rand_score(labels_a, labels_b))
