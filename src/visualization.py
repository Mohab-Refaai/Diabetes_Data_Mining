"""All project figures.  Every function returns a matplotlib Figure and, when
`save` is given, writes a 150-dpi PNG into outputs/figures/.

Colour rules: Non-diabetic = blue, Diabetic = orange everywhere; correlation
uses a blue-gray-red diverging map centred on 0; cluster scatters pair colour
with marker shape so identity never relies on colour alone.
"""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:  # headless for scripts/Streamlit, inline in Jupyter
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

from . import config as C  # noqa: E402

CLASS_PALETTE = {0: C.COLOR_NEG, 1: C.COLOR_POS}
CLASS_LABEL_PALETTE = {C.CLASS_NAMES[0]: C.COLOR_NEG, C.CLASS_NAMES[1]: C.COLOR_POS}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
DIVERGING_CMAP = LinearSegmentedColormap.from_list("bgr", C.DIVERGING)


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": C.TEXT, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.labelsize": 10, "xtick.color": C.TEXT_2,
        "ytick.color": C.TEXT_2, "grid.color": C.GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "font.family": "DejaVu Sans",
    })


set_style()


def _save(fig, save):
    if save:
        C.FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIGURES / f"{save}.png")
    return fig


def _labelled(y):
    return pd.Series(y).map(C.CLASS_NAMES)


# ============================================================ EDA
def line_plot_not_applicable(save=None):
    """Documented placeholder: the dataset has no time axis, so no line plot."""
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.axis("off")
    ax.text(0.5, 0.62, "Line plot: not applicable", ha="center", fontsize=14, weight="bold", color=C.TEXT)
    ax.text(0.5, 0.30, "The Pima dataset has no timestamp or time-ordered feature.\n"
            "Row order is not time, so a line plot would invent a trend that does not exist.",
            ha="center", fontsize=10, color=C.TEXT_2)
    return _save(fig, save)


def class_bar(y, save=None):
    counts = _labelled(y).value_counts().reindex(list(C.CLASS_NAMES.values()))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=[C.COLOR_NEG, C.COLOR_POS], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v} ({100 * v / counts.sum():.1f}%)",
                ha="center", color=C.TEXT, fontsize=10)
    ax.set(title="Outcome class counts", xlabel="Outcome", ylabel="Number of patients")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    return _save(fig, save)


def class_pie(y, save=None):
    counts = _labelled(y).value_counts().reindex(list(C.CLASS_NAMES.values()))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(counts.values, labels=[f"{k}\n{v} patients" for k, v in counts.items()],
           colors=[C.COLOR_NEG, C.COLOR_POS], autopct="%1.1f%%", startangle=90,
           wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"color": C.TEXT})
    ax.set_title("Diabetes class distribution")
    return _save(fig, save)


def missing_bar(miss: pd.DataFrame, title="Missing values per feature", save=None):
    m = miss["missing_pct"].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(m.index, m.values, color=C.COLOR_NEG, height=0.6)
    for i, v in enumerate(m.values):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9, color=C.TEXT)
    ax.set(title=title, xlabel="Missing (% of records)")
    ax.set_xlim(0, max(m.max() * 1.18, 5))
    ax.grid(axis="y", visible=False)
    return _save(fig, save)


def missing_matrix(df: pd.DataFrame, save=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(df[C.FEATURES].isnull().T, cbar=False, cmap=["#f4f4f4", C.COLOR_POS], ax=ax)
    ax.set(title="Missingness map (orange = missing after zero-to-NaN)", xlabel="Record index", ylabel="")
    ax.set_xticks([])
    return _save(fig, save)


def histograms(df: pd.DataFrame, hue=None, save=None):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, f in zip(axes.ravel(), C.FEATURES):
        if hue is not None:
            sns.histplot(data=df.assign(_y=_labelled(hue).values), x=f, hue="_y", bins=25,
                         palette=CLASS_LABEL_PALETTE, element="step", stat="count", ax=ax,
                         common_norm=False, legend=(f == C.FEATURES[0]))
            if f == C.FEATURES[0] and ax.get_legend():
                ax.get_legend().set_title("")
        else:
            sns.histplot(df[f].dropna(), bins=25, color=C.COLOR_NEG, ax=ax)
        ax.set(title=f, xlabel="", ylabel="Count")
        ax.text(0.97, 0.92, f"skew {df[f].skew():.2f}", transform=ax.transAxes, ha="right",
                fontsize=8, color=C.TEXT_2)
    fig.suptitle("Feature distributions" + (" by Outcome" if hue is not None else ""), weight="bold")
    fig.tight_layout()
    return _save(fig, save)


def qq_plots(df: pd.DataFrame, features=("Glucose", "Insulin", "BMI"), save=None):
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4.2))
    for ax, f in zip(np.atleast_1d(axes), features):
        (osm, osr), (slope, intercept, r) = stats.probplot(df[f].dropna(), dist="norm")
        ax.scatter(osm, osr, s=10, color=C.COLOR_NEG, alpha=0.7)
        ax.plot(osm, slope * np.asarray(osm) + intercept, color=C.COLOR_POS, lw=2, label="Normal reference")
        ax.set(title=f"Q-Q plot: {f} (r = {r:.3f})", xlabel="Theoretical normal quantiles",
               ylabel=f"Observed {f}")
        ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, save)


def boxplots(df: pd.DataFrame, title: str, save=None):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for ax, f in zip(axes.ravel(), C.FEATURES):
        sns.boxplot(y=df[f], ax=ax, color="#b6d5f8", width=0.45,
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": C.COLOR_POS,
                                "markeredgecolor": "none"})
        ax.set(title=f, ylabel="")
    fig.suptitle(title, weight="bold")
    fig.tight_layout()
    return _save(fig, save)


def boxplots_before_after(before: pd.DataFrame, after: pd.DataFrame, save=None):
    long = pd.concat([
        before[C.FEATURES].melt(var_name="feature").assign(stage="Raw (zeros included)"),
        after[C.FEATURES].melt(var_name="feature").assign(stage="Cleaned + imputed"),
    ])
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, f in zip(axes.ravel(), C.FEATURES):
        sns.boxplot(data=long[long.feature == f], x="stage", y="value", hue="stage", ax=ax,
                    palette=["#b6d5f8", "#fbc9ad"], width=0.5, legend=False,
                    flierprops={"marker": "o", "markersize": 3})
        ax.set(title=f, xlabel="", ylabel="")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Boxplots before vs after cleaning (zero-to-NaN + imputation)", weight="bold")
    fig.tight_layout()
    return _save(fig, save)


def scatter_glucose_bmi(df: pd.DataFrame, y, save=None):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cls, mk in ((0, "o"), (1, "^")):
        d = df[np.asarray(y) == cls]
        ax.scatter(d["Glucose"], d["BMI"], s=26, marker=mk, color=CLASS_PALETTE[cls], alpha=0.65,
                   edgecolor="white", linewidth=0.5, label=C.CLASS_NAMES[cls])
    ax.set(title="Glucose vs BMI by Outcome", xlabel="Glucose (mg/dL)", ylabel="BMI (kg/m²)")
    ax.legend(title="")
    return _save(fig, save)


def bubble_plot(df: pd.DataFrame, y, size_feature="Age", save=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    s = df[size_feature]
    sizes = 10 + 140 * (s - s.min()) / (s.max() - s.min())
    for cls, mk in ((0, "o"), (1, "^")):
        m = np.asarray(y) == cls
        ax.scatter(df.loc[m, "Glucose"], df.loc[m, "BMI"], s=sizes[m], marker=mk, alpha=0.45,
                   color=CLASS_PALETTE[cls], edgecolor="white", linewidth=0.6, label=C.CLASS_NAMES[cls])
    for v in np.percentile(s, [10, 50, 90]).round():
        ax.scatter([], [], s=10 + 140 * (v - s.min()) / (s.max() - s.min()), color="#999999",
                   alpha=0.5, label=f"{size_feature} {v:.0f}")
    ax.set(title=f"Bubble plot: Glucose vs BMI, bubble size = {size_feature}",
           xlabel="Glucose (mg/dL)", ylabel="BMI (kg/m²)")
    ax.legend(loc="upper left", fontsize=8, labelspacing=1.2)
    return _save(fig, save)


def correlation_heatmap(df: pd.DataFrame, save=None, title="Pearson correlation matrix"):
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=DIVERGING_CMAP, vmin=-1, vmax=1,
                center=0, square=True, linewidths=1, linecolor="white", ax=ax,
                cbar_kws={"label": "Pearson r", "shrink": 0.8}, annot_kws={"size": 8})
    ax.set_title(title)
    return _save(fig, save)


def pairplot(df: pd.DataFrame, y, features=("Glucose", "BMI", "Age", "Insulin", "DiabetesPedigreeFunction"),
             save=None):
    d = df[list(features)].copy()
    d["Outcome"] = _labelled(y).values
    g = sns.pairplot(d, hue="Outcome", palette=CLASS_LABEL_PALETTE, markers=["o", "^"],
                     plot_kws={"s": 14, "alpha": 0.55, "edgecolor": "none"}, diag_kind="kde",
                     corner=True, height=2.1)
    g.figure.suptitle("Pairplot of key features by Outcome", weight="bold", y=1.01)
    return _save(g.figure, save)


# ============================================================ outliers
def outlier_score_hist(result, save=None, extra_lines: dict | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sc = result.score
    ax.hist(sc, bins=40, color="#9dc8f7", edgecolor="white")
    ax.axvline(result.score_threshold, color=C.COLOR_POS, lw=2,
               label=f"Threshold = {result.score_threshold:g} ({result.n_flagged} records, {result.pct_flagged}%)")
    for lbl, v in (extra_lines or {}).items():
        ax.axvline(v, color="#666666", lw=1.2, ls="--", label=lbl)
    unit = {"IQR": "distance beyond fence (IQR units)"}.get(result.method, "max |z| across features")
    ax.set(title=f"{result.method}: record outlier score", xlabel=f"Outlier score = {unit}",
           ylabel="Number of records")
    ax.legend(fontsize=8)
    return _save(fig, save)


def outlier_method_comparison(table: pd.DataFrame, save=None):
    feats = [c for c in table.columns if c.startswith("n_")]
    long = table.melt(id_vars="method", value_vars=feats, var_name="feature", value_name="flagged")
    long["feature"] = long["feature"].str[2:]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 2.6]})
    pal = dict(zip(table["method"], C.CATEGORICAL[:3]))
    axes[0].bar(table["method"], table["flagged_pct"], color=[pal[m] for m in table["method"]], width=0.55)
    for i, (n, p) in enumerate(zip(table["flagged_records"], table["flagged_pct"])):
        axes[0].text(i, p + 0.4, f"{n} ({p}%)", ha="center", fontsize=9)
    axes[0].set(title="Records flagged by method", ylabel="% of records", xlabel="")
    axes[0].tick_params(axis="x", labelsize=8)
    sns.barplot(data=long, x="feature", y="flagged", hue="method", palette=pal, ax=axes[1])
    axes[1].set(title="Flagged values per feature", xlabel="", ylabel="Flagged values")
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    axes[1].legend(title="")
    fig.tight_layout()
    return _save(fig, save)


def outlier_scatter(df: pd.DataFrame, result, x="Glucose", y="Insulin", save=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    f = result.record_flag
    ax.scatter(df.loc[~f, x], df.loc[~f, y], s=14, color="#9dc8f7", label="Not flagged")
    ax.scatter(df.loc[f, x], df.loc[f, y], s=28, marker="X", color=C.COLOR_POS, label="Flagged")
    ax.set(title=f"{result.method} outliers ({result.n_flagged} records)", xlabel=x, ylabel=y)
    ax.legend()
    return _save(fig, save)


# ============================================================ classification
def confusion_matrices(evals: dict, save=None):
    n = len(evals)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, e) in zip(axes, evals.items()):
        cm = e["confusion"]
        annot = np.array([[f"{v}\n{lbl}" for v, lbl in zip(r, l)] for r, l in
                          zip(cm, [["TN", "FP"], ["FN", "TP"]])])
        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax, square=True,
                    xticklabels=list(C.CLASS_NAMES.values()), yticklabels=list(C.CLASS_NAMES.values()),
                    linewidths=2, linecolor="white", annot_kws={"size": 11})
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the held-out test set", weight="bold")
    fig.tight_layout()
    return _save(fig, save)


def roc_curves(curve_data: dict, save=None):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, (name, c) in enumerate(curve_data.items()):
        ax.plot(c["fpr"], c["tpr"], lw=2, color=C.CATEGORICAL[i], label=f"{name} (AUC {c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Chance")
    ax.set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate (Recall)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, save)


def pr_curves(curve_data: dict, prevalence: float, save=None):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, (name, c) in enumerate(curve_data.items()):
        ax.plot(c["recall"], c["precision"], lw=2, color=C.CATEGORICAL[i], label=f"{name} (AP {c['ap']:.3f})")
    ax.axhline(prevalence, ls="--", color="#999999", lw=1, label=f"No-skill ({prevalence:.2f})")
    ax.set(title="Precision-Recall curves (test set)", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, save)


def metric_bars(table: pd.DataFrame, metrics=("Accuracy", "Precision", "Recall", "F1", "ROC_AUC"), save=None):
    long = table[list(metrics)].reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 5))
    pal = dict(zip(table.index, C.CATEGORICAL))
    sns.barplot(data=long, x="Metric", y="Score", hue="Model", palette=pal, ax=ax)
    ax.set(title="Classifier comparison on the test set", ylim=(0, 1), xlabel="", ylabel="Score")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return _save(fig, save)


def feature_importance_plot(imp: pd.Series, title: str, save=None):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp.index, imp.values, color=C.COLOR_NEG, height=0.6)
    ax.set(title=title, xlabel="Importance (mean decrease in impurity)")
    ax.grid(axis="y", visible=False)
    return _save(fig, save)


def coefficient_plot(coefs: pd.DataFrame, save=None):
    c = coefs["coefficient"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(c.index, c.values, color=[C.COLOR_POS if v > 0 else C.COLOR_NEG for v in c.values], height=0.6)
    ax.axvline(0, color="#666666", lw=1)
    ax.set(title="Logistic Regression coefficients (standardised features)",
           xlabel="Log-odds change per +1 SD  (orange raises, blue lowers diabetes odds)")
    ax.grid(axis="y", visible=False)
    return _save(fig, save)


def scaling_effect_plot(scal: pd.DataFrame, metric="cv_auc", save=None):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pal = dict(zip(["none", "standard", "minmax"], C.CATEGORICAL[:3]))
    sns.barplot(data=scal, x="model", y=metric, hue="scaling", palette=pal, ax=ax)
    lo = max(0, scal[metric].min() - 0.08)
    ax.set(title=f"Effect of scaling on 5-fold CV {metric.replace('cv_', '').upper()} (training set)",
           xlabel="", ylabel=metric, ylim=(lo, 1))
    ax.legend(title="Scaling")
    return _save(fig, save)


# ============================================================ clustering
def elbow_silhouette(scan: pd.DataFrame, chosen_k: int | None = None, title_prefix="K-Means", save=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(scan["k"], scan["SSE"], marker="o", color=C.COLOR_NEG, lw=2)
    axes[0].set(title=f"{title_prefix} elbow curve", xlabel="Number of clusters K", ylabel="SSE (inertia)")
    axes[1].plot(scan["k"], scan["Silhouette"], marker="o", color=C.COLOR_POS, lw=2)
    axes[1].set(title=f"{title_prefix} silhouette score by K", xlabel="Number of clusters K", ylabel="Silhouette")
    if chosen_k:
        for ax in axes:
            ax.axvline(chosen_k, ls="--", color="#666666", lw=1)
            ax.text(chosen_k, ax.get_ylim()[1], f" K={chosen_k}", va="top", fontsize=9, color="#666666")
    fig.tight_layout()
    return _save(fig, save)


def dendrogram_plot(Z: np.ndarray, k: int | None = None, save=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    kw = {}
    if k:
        kw["color_threshold"] = Z[-(k - 1), 2]
    dendrogram(Z, truncate_mode="lastp", p=40, show_leaf_counts=True, leaf_rotation=90,
               leaf_font_size=7, ax=ax, above_threshold_color="#999999", **kw)
    if k:
        ax.axhline(Z[-(k - 1), 2], ls="--", color=C.COLOR_POS, lw=1.2, label=f"Cut for K={k}")
        ax.legend()
    ax.set(title="Hierarchical clustering dendrogram (Ward linkage, standardised features, last 40 merges)",
           xlabel="Merged cluster (leaf size in brackets)", ylabel="Ward distance")
    return _save(fig, save)


def pca_scatter(coords: np.ndarray, labels: np.ndarray, var_ratio, title: str, save=None, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, k in enumerate(np.unique(labels)):
        m = labels == k
        ax.scatter(coords[m, 0], coords[m, 1], s=18, marker=MARKERS[i % len(MARKERS)],
                   color=C.CATEGORICAL[i % len(C.CATEGORICAL)], alpha=0.7, edgecolor="white",
                   linewidth=0.4, label=f"Cluster {k} (n={m.sum()})")
    ax.set(title=title, xlabel=f"PC1 ({100 * var_ratio[0]:.1f}% var)", ylabel=f"PC2 ({100 * var_ratio[1]:.1f}% var)")
    ax.legend(fontsize=8)
    if own:
        return _save(ax.figure, save)
    return ax.figure


def pca_side_by_side(coords, label_sets: dict, var_ratio, save=None):
    fig, axes = plt.subplots(1, len(label_sets), figsize=(6.3 * len(label_sets), 5))
    for ax, (t, lab) in zip(np.atleast_1d(axes), label_sets.items()):
        pca_scatter(coords, lab, var_ratio, t, ax=ax)
    fig.tight_layout()
    return _save(fig, save)


def cluster_sizes(label_sets: dict, save=None):
    fig, axes = plt.subplots(1, len(label_sets), figsize=(5.5 * len(label_sets), 3.8))
    for ax, (t, lab) in zip(np.atleast_1d(axes), label_sets.items()):
        ks, n = np.unique(lab, return_counts=True)
        ax.bar([f"C{k}" for k in ks], n, color=[C.CATEGORICAL[i] for i in range(len(ks))], width=0.55)
        for i, v in enumerate(n):
            ax.text(i, v + 4, str(v), ha="center", fontsize=9)
        ax.set(title=f"{t}: cluster sizes", ylabel="Patients", ylim=(0, n.max() * 1.15))
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, save)


def cluster_profile_heatmap(profile: pd.DataFrame, overall_mean: pd.Series, overall_std: pd.Series,
                            title: str, save=None):
    z = (profile[C.FEATURES] - overall_mean[C.FEATURES]) / overall_std[C.FEATURES]
    fig, ax = plt.subplots(figsize=(11, 0.75 * len(profile) + 1.8))
    annot = profile[C.FEATURES].round(1).astype(str)
    sns.heatmap(z, annot=annot, fmt="", cmap=DIVERGING_CMAP, center=0, vmin=-1.5, vmax=1.5,
                linewidths=1, linecolor="white", ax=ax, cbar_kws={"label": "Deviation from overall mean (SD)"},
                yticklabels=[f"Cluster {k} (n={s})" for k, s in zip(profile.index, profile["Size"])])
    ax.set(title=title + " - cell text = cluster mean in original units", xlabel="", ylabel="")
    ax.set_xticklabels([("DPF" if t.get_text() == "DiabetesPedigreeFunction" else t.get_text())
                        for t in ax.get_xticklabels()], rotation=30, ha="right")
    return _save(fig, save)


def cluster_outcome_bar(table: pd.DataFrame, title: str, save=None):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    r = table["diabetic_rate_%"]
    ax.bar([f"C{k}" for k in r.index], r.values, color=C.COLOR_POS, width=0.55)
    for i, v in enumerate(r.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set(title=title, ylabel="Diabetic share (%)", ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    return _save(fig, save)
