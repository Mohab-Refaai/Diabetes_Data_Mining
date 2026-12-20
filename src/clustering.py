"""Patient segmentation with K-Means and Agglomerative (hierarchical) clustering.

Outcome is NEVER an input: only the eight patient features are clustered.
Outcome may be cross-tabulated with cluster labels afterwards, for
exploration only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA

from . import config as C
from .evaluation import agreement, clustering_metrics
from .preprocessing import make_scaler


def prepare_matrix(df_imputed: pd.DataFrame, scaling: str = "standard") -> np.ndarray:
    X = df_imputed[C.FEATURES].to_numpy(dtype=float)  # Outcome excluded by construction
    return np.asarray(make_scaler(scaling).fit_transform(X), dtype=float)


def kmeans_scan(X: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    """SSE (inertia) and silhouette for each K - feeds the elbow/silhouette plots."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(X)
        m = clustering_metrics(X, km.labels_)
        rows.append({"k": k, "SSE": km.inertia_, "Silhouette": m["Silhouette"]})
    return pd.DataFrame(rows)


def agglomerative_scan(X: np.ndarray, k_range=range(2, 11), linkage_method: str = "ward") -> pd.DataFrame:
    rows = []
    for k in k_range:
        lab = AgglomerativeClustering(n_clusters=k, linkage=linkage_method).fit_predict(X)
        m = clustering_metrics(X, lab)
        rows.append({"k": k, "SSE": m["SSE"], "Silhouette": m["Silhouette"]})
    return pd.DataFrame(rows)


def choose_k(scan: pd.DataFrame, tolerance: float = 0.01) -> int:
    """Documented rule: among K whose silhouette is within `tolerance` of the
    best, take the largest K (more segments at no real loss of separation)."""
    best = scan["Silhouette"].max()
    return int(scan.loc[scan["Silhouette"] >= best - tolerance, "k"].max())


def run_kmeans(X: np.ndarray, k: int):
    if k < 2:
        raise ValueError("Choose at least 2 clusters.")
    km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(X)
    return km.labels_, km


def run_agglomerative(X: np.ndarray, k: int, linkage_method: str = "ward"):
    if k < 2:
        raise ValueError("Choose at least 2 clusters.")
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    return model.fit_predict(X), model


def run(method: str, X: np.ndarray, k: int, linkage_method: str = "ward"):
    if method == "K-Means":
        return run_kmeans(X, k)
    if method in ("Hierarchical", "Agglomerative"):
        return run_agglomerative(X, k, linkage_method)
    raise ValueError(f"Unknown clustering method '{method}'")


def linkage_matrix(X: np.ndarray, method: str = "ward") -> np.ndarray:
    return linkage(X, method=method)


def pca_2d(X: np.ndarray):
    pca = PCA(n_components=2, random_state=C.RANDOM_STATE)
    return pca.fit_transform(X), pca.explained_variance_ratio_


def relabel_by_glucose(df_imputed: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Renumber clusters by ascending mean Glucose so labels are stable/readable."""
    means = pd.Series(df_imputed["Glucose"].values).groupby(labels).mean().sort_values()
    mapping = {old: new for new, old in enumerate(means.index)}
    return np.array([mapping[l] for l in labels])


def cluster_profiles(df_imputed: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mean of each ORIGINAL-unit feature per cluster, plus size."""
    d = df_imputed[C.FEATURES].copy()
    d["Cluster"] = labels
    prof = d.groupby("Cluster").mean().round(2)
    prof.insert(0, "Size", d.groupby("Cluster").size())
    prof.insert(1, "Size_%", (100 * prof["Size"] / len(d)).round(1))
    return prof


def describe_clusters(profile: pd.DataFrame, overall_mean: pd.Series,
                      overall_std: pd.Series | None = None, top: int = 3) -> dict[int, str]:
    """Short text per cluster: the features whose cluster mean deviates most
    from the overall mean, measured in overall standard deviations."""
    out = {}
    std = overall_std if overall_std is not None else pd.Series(1.0, index=C.FEATURES)
    for k, row in profile.iterrows():
        z = ((row[C.FEATURES] - overall_mean[C.FEATURES]) / std[C.FEATURES].replace(0, np.nan)).dropna()
        feats = z.abs().sort_values(ascending=False).index[:top]
        parts = [f"{'higher' if z[f] > 0 else 'lower'} {f} ({row[f]:.1f} vs {overall_mean[f]:.1f}, {z[f]:+.1f} SD)"
                 for f in feats]
        out[int(k)] = "; ".join(parts)
    return out


def outcome_by_cluster(labels: np.ndarray, y: pd.Series) -> pd.DataFrame:
    """Exploratory, post-hoc: diabetic share per cluster (Outcome not used to fit)."""
    t = pd.crosstab(pd.Series(labels, name="Cluster"), pd.Series(y.values, name="Outcome").map(C.CLASS_NAMES))
    t["diabetic_rate_%"] = (100 * t.get("Diabetic", 0) / t.sum(axis=1)).round(1)
    return t


def compare_methods(df_imputed: pd.DataFrame, k: int) -> pd.DataFrame:
    """K-Means vs Agglomerative, on scaled and unscaled inputs."""
    rows = []
    for scaling in ("none", "standard"):
        X = prepare_matrix(df_imputed, scaling)
        lk, _ = run_kmeans(X, k)
        la, _ = run_agglomerative(X, k)
        for name, lab in (("K-Means", lk), ("Hierarchical (Ward)", la)):
            m = clustering_metrics(X, lab)
            sizes = np.bincount(lab)
            rows.append({"method": name, "scaling": scaling, "k": k, "SSE": round(m["SSE"], 2),
                         "Silhouette": round(m["Silhouette"], 4),
                         "smallest_cluster": int(sizes.min()), "largest_cluster": int(sizes.max()),
                         "ARI_vs_other_method": round(agreement(lk, la), 4)})
    return pd.DataFrame(rows)
