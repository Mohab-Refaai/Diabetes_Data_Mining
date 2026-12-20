"""Diabetes Risk Analysis & Patient Segmentation - Streamlit dashboard.

Run from the project root:   streamlit run app/app.py

Every number on every page is computed live by the project's own modules in
src/ (nothing is hard-coded).  Educational tool only - not a diagnostic device.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import classification as M  # noqa: E402
from src import clustering as K  # noqa: E402
from src import config as C  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import outlier_detection as O  # noqa: E402
from src import preprocessing as P  # noqa: E402
from src import visualization as V  # noqa: E402

st.set_page_config(page_title="Diabetes Data Mining", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px;}
div[data-testid="stMetric"] {background: #f5f8fc; border: 1px solid #e3eaf3; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {color: #4a5568; font-weight: 600;}
.disclaimer {background: #fff6ec; border-left: 4px solid #f47230; padding: 10px 14px; border-radius: 6px;
             font-size: 0.9rem; color: #5a3a1a; margin-bottom: 0.8rem;}
.band {display:inline-block; padding: 6px 16px; border-radius: 16px; font-weight: 700; color: #191919;}
.band-Low {background:#cce3fd;} .band-Moderate {background:#fde3a7;} .band-High {background:#fbc9ad;}
</style>
""", unsafe_allow_html=True)

DISCLAIMER = ("<div class='disclaimer'><b>Educational data-mining tool — not a medical diagnosis system.</b> "
              "Models are trained on the Pima Indians Diabetes Database (women of Pima heritage, age ≥ 21). "
              "Probabilities and risk bands are illustrative model scores, not clinically validated risk estimates.</div>")


# ============================================================ data & caching
@st.cache_data(show_spinner=False)
def load_default() -> pd.DataFrame:
    return P.load_raw(C.RAW_CSV)


@st.cache_data(show_spinner=False)
def clean(df_raw: pd.DataFrame):
    df, log = P.clean_dataset(df_raw)
    return df, log.n_duplicates, log.dropped_columns, log.zero_table


@st.cache_data(show_spinner=False)
def imputed(df: pd.DataFrame) -> pd.DataFrame:
    return P.impute_full(df)


def read_upload(file) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the file as CSV: {exc}")
        return None
    df.columns = [str(c).strip() for c in df.columns]
    try:
        for w in P.validate_schema(df):
            st.warning(w)
    except P.SchemaError as exc:
        st.error(str(exc))
        return None
    return df


def current_raw() -> tuple[pd.DataFrame, str]:
    if "uploaded_df" in st.session_state and st.session_state.get("use_upload"):
        return st.session_state["uploaded_df"], st.session_state.get("upload_name", "uploaded file")
    return load_default(), "default Pima dataset (768 records)"


def fig_out(fig):
    st.pyplot(fig, clear_figure=True, width="stretch")


def csv_download(df: pd.DataFrame, label: str, name: str, key: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name,
                       mime="text/csv", key=key, on_click="ignore")


# ============================================================ sidebar
st.sidebar.title("🩺 Diabetes Data Mining")
PAGES = ["Dashboard", "Data Explorer", "Diabetes Classification", "Outlier Detection",
         "Patient Clustering", "Model Comparison"]
page = st.sidebar.radio("Navigate", PAGES, key="page")
st.sidebar.divider()
active_slot = st.sidebar.empty()   # filled after the page runs, so uploads show immediately
st.sidebar.caption("Upload or switch datasets on the *Data Explorer* page.")
st.sidebar.divider()
st.sidebar.caption("Pima Indians Diabetes Database · scikit-learn pipelines · seed 42")


# ============================================================ page 1
def page_dashboard():
    st.title("Diabetes Risk Analysis & Patient Segmentation")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    raw, name = current_raw()
    df, n_dup, _, zero_tab = clean(raw)
    has_y = C.TARGET in df
    c = st.columns(4)
    c[0].metric("Total records", f"{len(raw):,}")
    if has_y:
        n_pos = int(df[C.TARGET].sum())
        c[1].metric("Diabetic", f"{n_pos:,}", help="Outcome = 1")
        c[2].metric("Non-diabetic", f"{len(df) - n_pos:,}", help="Outcome = 0")
    else:
        c[1].metric("Diabetic", "n/a")
        c[2].metric("Non-diabetic", "n/a")
    c[3].metric("Incomplete records", f"{int(df[C.FEATURES].isnull().any(axis=1).sum()):,}",
                help="Records with at least one missing value (impossible zeros counted as missing)")
    if has_y:
        st.caption(f"Diabetic share: {100 * n_pos / len(df):.1f}% · non-diabetic: {100 * (len(df) - n_pos) / len(df):.1f}%")
    st.caption(f"Data source: {name}. Duplicates removed: {n_dup}.")

    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("Class distribution")
        if has_y:
            fig_out(V.class_bar(df[C.TARGET]))
        else:
            st.info("No Outcome column in this dataset.")
    with right:
        st.subheader("Key feature statistics (after zero→missing)")
        stats = df[C.FEATURES].describe().T[["count", "mean", "50%", "std", "min", "max"]]
        stats = stats.rename(columns={"50%": "median"}).round(2)
        if has_y:
            stats["mean (diabetic)"] = df[df[C.TARGET] == 1][C.FEATURES].mean().round(2)
            stats["mean (non-diabetic)"] = df[df[C.TARGET] == 0][C.FEATURES].mean().round(2)
        st.dataframe(stats, width="stretch")
    st.subheader("Dataset preview")
    st.dataframe(raw.head(15), width="stretch")


# ============================================================ page 2
def page_explorer():
    st.title("Data Explorer")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Upload a CSV with the 8 feature columns (Outcome optional)", type=["csv"])
        up_id = None if up is None else f"{up.name}-{up.size}-{getattr(up, 'file_id', '')}"
        if up is not None and up_id != st.session_state.get("upload_id"):
            st.session_state["upload_id"] = up_id      # process each new file once
            df_up = read_upload(up)
            if df_up is not None:
                st.session_state["uploaded_df"] = df_up
                st.session_state["upload_name"] = f"{up.name} ({len(df_up)} records)"
                st.session_state["use_upload"] = True
                st.success(f"Loaded {up.name}: {df_up.shape[0]} rows × {df_up.shape[1]} columns.")
    with c2:
        st.write("")
        st.write("")
        if st.button("Load default dataset", width="stretch"):
            st.session_state["use_upload"] = False
            st.success("Default Pima dataset loaded.")
    raw, name = current_raw()
    df, n_dup, dropped, zero_tab = clean(raw)
    st.caption(f"Active data: **{name}**")

    tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Missing values", "Distributions", "Correlation"])
    with tab1:
        st.dataframe(raw, width="stretch", height=380)
        st.caption(f"{raw.shape[0]} rows × {raw.shape[1]} columns · duplicates found: {n_dup} · "
                   f"columns dropped: {', '.join(dropped) if dropped else 'none'}")
    with tab2:
        st.markdown("Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible "
                    "measurements and are treated as **missing**. Zero pregnancies is a valid value.")
        a, b = st.columns([1, 1.2])
        with a:
            ms = P.missing_summary(df[C.FEATURES])
            st.dataframe(ms, width="stretch")
            st.dataframe(zero_tab, width="stretch", hide_index=True)
        with b:
            fig_out(V.missing_bar(ms, "Missing values after zero→NaN"))
    with tab3:
        feat = st.selectbox("Feature", C.FEATURES, index=1)
        by = st.checkbox("Split by Outcome", value=C.TARGET in df, disabled=C.TARGET not in df)
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        if by and C.TARGET in df:
            d = df.assign(Class=df[C.TARGET].map(C.CLASS_NAMES))
            sns.histplot(d, x=feat, hue="Class", bins=30, palette=V.CLASS_LABEL_PALETTE, element="step", ax=axes[0])
            sns.boxplot(d, x="Class", y=feat, hue="Class", palette=V.CLASS_LABEL_PALETTE, ax=axes[1], legend=False)
        else:
            sns.histplot(df[feat].dropna(), bins=30, color=C.COLOR_NEG, ax=axes[0])
            sns.boxplot(y=df[feat], color="#b6d5f8", ax=axes[1])
        axes[0].set_title(f"Histogram of {feat}"); axes[1].set_title(f"Boxplot of {feat}")
        fig.tight_layout()
        fig_out(fig)
        s = df[feat].dropna()
        st.caption(f"n = {len(s)}, mean = {s.mean():.2f}, median = {s.median():.2f}, "
                   f"SD = {s.std():.2f}, skewness = {s.skew():.2f}")
    with tab4:
        fig_out(V.correlation_heatmap(imputed(df)))


# ============================================================ page 3
@st.cache_data(show_spinner=False)
def tuned_defaults() -> dict:
    """Best CV parameters saved by the notebook (if it has been run)."""
    import json
    f = C.MODELS / "model_manifest.json"
    return json.loads(f.read_text()).get("best_params", {}) if f.exists() else {}


def _param_widgets(model_name: str) -> dict:
    params = {}
    tuned = tuned_defaults().get(model_name, {})
    st.caption("Defaults = parameters tuned by 5-fold CV in the notebook." if tuned else "")
    for p, (kind, default, opts) in M.GUI_PARAMS[model_name].items():
        t = tuned.get(p, default)
        if kind == "int" and isinstance(t, (int, float)) and opts[0] <= t <= opts[1]:
            default = int(t)
        elif kind == "float" and t in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0]:
            default = float(t)
        elif kind == "choice" and t in opts:
            default = t
        key = f"p_{model_name}_{p}"
        if kind == "int":
            params[p] = st.slider(p, opts[0], opts[1], default, key=key)
        elif kind == "float":
            params[p] = st.select_slider(p, options=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0],
                                         value=default, key=key)
        else:
            params[p] = st.selectbox(p, opts, index=opts.index(default), key=key)
    return params


@st.cache_resource(show_spinner=False)
def train_cached(model_name: str, scaling: str, params_items: tuple, data_key: str, _df: pd.DataFrame):
    X_tr, X_te, y_tr, y_te = P.split_xy(_df)
    model = M.fit_model(model_name, X_tr, y_tr, scaling, dict(params_items))
    return model, X_te, y_te


def page_classification():
    st.title("Diabetes Classification")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    raw, name = current_raw()
    df, *_ = clean(raw)
    train_df = df
    if C.TARGET not in df:
        st.info("The active dataset has no Outcome column, so models are trained on the default Pima dataset; "
                "your uploaded records can still be scored in the batch section below.")
        train_df, *_ = clean(load_default())

    with st.sidebar:
        st.subheader("Model settings")
        model_name = st.selectbox("Algorithm", M.MODEL_NAMES, index=M.MODEL_NAMES.index("Logistic Regression"))
        default_scaling = M.MODEL_SPECS[model_name][1]
        scaling = st.selectbox("Scaling", ["standard", "minmax", "none"],
                               index=["standard", "minmax", "none"].index(default_scaling),
                               help="Scaler is fitted on the training split only.")
        params = _param_widgets(model_name)

    if len(train_df) < 50 or train_df[C.TARGET].nunique() < 2:
        st.error("Training needs at least 50 labelled records containing both classes.")
        return
    data_key = f"{len(train_df)}-{int(train_df[C.TARGET].sum())}-{pd.util.hash_pandas_object(train_df).sum()}"
    with st.spinner(f"Training {model_name} (stratified 80/20 split, seed 42)…"):
        try:
            model, X_te, y_te = train_cached(model_name, scaling, tuple(sorted(params.items())), data_key, train_df)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Training failed: {exc}")
            return
    ev = E.evaluate_model(model, X_te, y_te)
    m = ev["metrics"]
    st.subheader(f"{model_name} — held-out test set ({len(y_te)} patients)")
    keys = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Specificity"]
    for row in (keys[:3], keys[3:]):
        for col, k in zip(st.columns(3), row):
            col.metric(k.replace("_", "-"), f"{m[k]:.3f}")
    a, b = st.columns(2)
    with a:
        fig_out(V.confusion_matrices({model_name: ev}))
    with b:
        fig_out(V.roc_curves(E.curves({model_name: ev}, y_te)))
    st.caption(f"False negatives (missed diabetic patients): **{m['FN']}** · False positives: **{m['FP']}**. "
               "For screening, Recall (sensitivity) matters more than Accuracy.")

    st.divider()
    st.subheader("Predict a single patient")
    with st.form("patient"):
        cc = st.columns(4)
        lim = C.PLAUSIBLE_RANGES
        vals = {
            "Pregnancies": cc[0].number_input("Pregnancies", 0, 20, 2, 1),
            "Glucose": cc[1].number_input("Glucose (mg/dL)", 0.0, 600.0, 120.0, 1.0),
            "BloodPressure": cc[2].number_input("Blood pressure (mm Hg)", 0.0, 180.0, 72.0, 1.0),
            "SkinThickness": cc[3].number_input("Skin thickness (mm)", 0.0, 120.0, 29.0, 1.0),
            "Insulin": cc[0].number_input("Insulin (µU/mL)", 0.0, 1200.0, 125.0, 1.0),
            "BMI": cc[1].number_input("BMI (kg/m²)", 0.0, 80.0, 32.0, 0.1),
            "DiabetesPedigreeFunction": cc[2].number_input("Diabetes pedigree function", 0.0, 3.0, 0.47, 0.01),
            "Age": cc[3].number_input("Age (years)", 0, 110, 33, 1),
        }
        st.caption("Enter 0 for Glucose, Blood pressure, Skin thickness, Insulin or BMI if not measured — "
                   "it will be treated as missing and imputed (training-set median/mean).")
        submitted = st.form_submit_button("Run prediction", type="primary")
    if submitted:
        errors = []
        for f, v in vals.items():
            lo, hi = lim[f]
            if f in C.ZERO_AS_MISSING and v == 0:
                continue
            if not (lo <= v <= hi):
                errors.append(f"{f} = {v} is outside the plausible range {lo}–{hi}.")
        if vals["Age"] < 21:
            errors.append("The model was trained only on adults aged ≥ 21; Age must be ≥ 21.")
        missing_core = [f for f in ("Glucose", "BMI") if vals[f] == 0]
        if errors:
            for e_ in errors:
                st.error(e_)
        else:
            if missing_core:
                st.warning(f"{', '.join(missing_core)} not provided — imputed; the prediction is less reliable.")
            x = P.zeros_to_nan(pd.DataFrame([vals])[C.FEATURES])
            res = M.predict_with_bands(model, x).iloc[0]
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted class", res["predicted_label"])
            if "model_probability" in res:
                r2.metric("Model probability (diabetic)", f"{res['model_probability']:.1%}")
                r3.markdown(f"**Illustrative risk band**<br><span class='band band-{res['risk_band']}'>"
                            f"{res['risk_band']}</span>", unsafe_allow_html=True)
            st.caption("Bands: Low < 30 %, Moderate 30–60 %, High ≥ 60 % model probability (illustrative, not clinical).")
            st.session_state.setdefault("single_preds", []).append(
                {**vals, "model": model_name, "predicted": res["predicted_label"],
                 "probability": res.get("model_probability"), "risk_band": res.get("risk_band")})
    if st.session_state.get("single_preds"):
        hist = pd.DataFrame(st.session_state["single_preds"])
        st.dataframe(hist, width="stretch", hide_index=True)
        csv_download(hist, "Download single-patient predictions (CSV)", "single_patient_predictions.csv", "dl_single")

    st.divider()
    st.subheader("Batch prediction")
    st.caption("Scores the active dataset (default or uploaded). If it contains Outcome, metrics are shown. "
               "Note: for the default dataset, 80 % of rows were used for training, so those metrics are optimistic; "
               "use the test-set metrics above for honest evaluation.")
    if st.button("Score active dataset"):
        X_all = P.zeros_to_nan(P.clean_inconsistent(raw))[C.FEATURES]
        X_all = P.set_implausible_to_nan(X_all)
        out = M.predict_with_bands(model, X_all)
        if C.TARGET in raw:
            out["actual"] = pd.to_numeric(raw[C.TARGET], errors="coerce").values
            ok = out["actual"].notna()
            mm = E.classification_metrics(out.loc[ok, "actual"].astype(int), out.loc[ok, "predicted_class"],
                                          out.loc[ok, "model_probability"] if "model_probability" in out else None)
            st.dataframe(pd.DataFrame([mm]).round(4), width="stretch", hide_index=True)
        front = [c for c in ["predicted_label", "model_probability", "risk_band", "actual"] if c in out]
        out = out[front + [c for c in out.columns if c not in front]]
        st.dataframe(out.head(200), width="stretch")
        st.caption(f"Risk band counts: {out['risk_band'].value_counts().to_dict() if 'risk_band' in out else 'n/a'}")
        csv_download(out, "Download batch predictions (CSV)", "batch_predictions.csv", "dl_batch")


# ============================================================ page 4
def page_outliers():
    st.title("Outlier Detection")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    raw, _ = current_raw()
    df, *_ = clean(raw)
    with st.sidebar:
        st.subheader("Outlier settings")
        method = st.selectbox("Method", list(O.METHODS))
        _, arg, default = O.METHODS[method]
        rng = {"Standard Deviation": (1.0, 4.0), "IQR": (0.5, 4.0), "Z-Score": (1.5, 5.0)}[method]
        thr = st.slider(f"Threshold ({'k' if arg == 'k' else 't'})", rng[0], rng[1], float(default), 0.1)
        feats = st.multiselect("Features", C.FEATURES, default=C.FEATURES)
    if not feats:
        st.error("Select at least one feature.")
        return
    st.markdown({"Standard Deviation": f"Flags x outside **mean ± {thr:g}·SD** for each feature.",
                 "IQR": f"Flags x outside **[Q1 − {thr:g}·IQR, Q3 + {thr:g}·IQR]** (Tukey fences).",
                 "Z-Score": f"Flags **|z| > {thr:g}**, z = (x − mean)/SD."}[method]
                + " Missing (unrecorded) values are never flagged. An outlier is an unusual measurement — "
                  "**not** a diabetes diagnosis.")
    res = O.run_method(method, df[feats], thr)
    c = st.columns(3)
    c[0].metric("Flagged records", f"{res.n_flagged}")
    c[1].metric("Flagged records (%)", f"{res.pct_flagged:.2f}%")
    c[2].metric("Flagged values (cells)", f"{int(res.cell_flags.values.sum())}")
    a, b = st.columns(2)
    with a:
        fig_out(V.outlier_score_hist(res))
    with b:
        counts = res.per_feature_counts().sort_values()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.barh(counts.index, counts.values, color=C.COLOR_POS, height=0.6)
        ax.set(title="Flagged values per feature", xlabel="Count")
        fig_out(fig)
    st.subheader("Feature-level boxplots with bounds")
    show = st.multiselect("Boxplot features", feats, default=feats[:4], key="boxfeats")
    if show:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.8), squeeze=False)
        for ax, f in zip(axes[0], show):
            ax.boxplot(df[f].dropna(), widths=0.5, patch_artist=True,
                       boxprops={"facecolor": "#b6d5f8"}, flierprops={"markerfacecolor": C.COLOR_POS})
            lo, hi = res.bounds.loc[f, "lower"], res.bounds.loc[f, "upper"]
            ax.axhline(hi, color=C.COLOR_POS, ls="--", lw=1.2)
            ax.axhline(lo, color=C.COLOR_POS, ls="--", lw=1.2)
            ax.set_title(f"{f}\n{int(res.cell_flags[f].sum())} flagged", fontsize=10)
            ax.set_xticks([])
        fig.tight_layout()
        fig_out(fig)
        st.caption("Dashed lines = the method's lower/upper bounds at the chosen threshold.")
    st.subheader("Bounds used")
    st.dataframe(res.bounds.round(3), width="stretch")
    st.subheader("Detected records (sorted by outlier score)")
    flagged = res.flagged_records(df)
    st.dataframe(flagged, width="stretch", height=320)
    csv_download(flagged.reset_index().rename(columns={"index": "record_index"}),
                 "Download flagged records (CSV)", f"outliers_{method.replace(' ', '_').lower()}.csv", "dl_out")


# ============================================================ page 5
def page_clustering():
    st.title("Patient Clustering")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    raw, _ = current_raw()
    df, *_ = clean(raw)
    imp = imputed(df)
    with st.sidebar:
        st.subheader("Clustering settings")
        method = st.selectbox("Algorithm", ["K-Means", "Hierarchical"])
        k = st.slider("Number of clusters (K)", 2, 10, 3)
        scaling = st.selectbox("Scaling", ["standard", "minmax", "none"])
        linkage = st.selectbox("Linkage (hierarchical)", ["ward", "average", "complete"],
                               disabled=method != "Hierarchical")
        show_scan = st.checkbox("Show elbow & silhouette scan (K = 2–10)", value=True)
    if len(imp) < k + 1:
        st.error("Not enough records for this K.")
        return
    st.caption("Inputs: the 8 patient features only. **Outcome is never used to form clusters**; "
               "it is compared afterwards for exploration.")
    X = K.prepare_matrix(imp, scaling)
    labels, model = K.run(method, X, k, linkage)
    labels = K.relabel_by_glucose(imp, labels)
    met = E.clustering_metrics(X, labels)
    c = st.columns(4)
    c[0].metric("Clusters", met["n_clusters"])
    c[1].metric("SSE", f"{met['SSE']:,.0f}", help="Within-cluster sum of squared errors (in the scaled space)")
    c[2].metric("Silhouette", f"{met['Silhouette']:.3f}", help="-1 to 1; higher = better separated")
    c[3].metric("Min size", f"{np.bincount(labels).min()}", help="Patients in the smallest cluster")
    if scaling == "none":
        st.warning("Unscaled: Insulin's large range dominates all distances, so clusters mostly split on Insulin. "
                   "SSE/silhouette are not comparable across scalings.")
    a, b = st.columns([1.3, 1])
    coords, var = K.pca_2d(X)
    with a:
        fig_out(V.pca_scatter(coords, labels, var, f"{method} (K={k}, {scaling}) — PCA projection"))
    with b:
        fig_out(V.cluster_sizes({method: labels}))
    prof = K.cluster_profiles(imp, labels)
    fig_out(V.cluster_profile_heatmap(prof, imp[C.FEATURES].mean(), imp[C.FEATURES].std(), f"{method} cluster profiles"))
    st.subheader("Cluster profiles (means, original units)")
    st.dataframe(prof, width="stretch")
    for kk, txt in K.describe_clusters(prof, imp[C.FEATURES].mean(), imp[C.FEATURES].std()).items():
        st.markdown(f"- **Cluster {kk}:** {txt}")
    if C.TARGET in imp:
        st.subheader("Post-hoc comparison with Outcome (exploratory)")
        st.dataframe(K.outcome_by_cluster(labels, imp[C.TARGET]), width="stretch")
    if method == "Hierarchical":
        st.subheader("Dendrogram")
        fig_out(V.dendrogram_plot(K.linkage_matrix(X, linkage), k))
    if show_scan:
        st.subheader("Choosing K")
        scan = (K.kmeans_scan if method == "K-Means" else K.agglomerative_scan)(X)
        fig_out(V.elbow_silhouette(scan, k, method))
    out = imp.copy()
    out.insert(0, "cluster", labels)
    csv_download(out, "Download cluster labels (CSV)", f"clusters_{method.lower()}_k{k}.csv", "dl_clu")


# ============================================================ page 6
@st.cache_resource(show_spinner=False)
def full_comparison(data_key: str, _df: pd.DataFrame):
    X_tr, X_te, y_tr, y_te = P.split_xy(_df)
    best = M.tune_all(X_tr, y_tr)
    evals = {n: E.evaluate_model(tm.pipeline, X_te, y_te) for n, tm in best.items()}
    table = E.comparison_table(evals, {n: {"CV_AUC": tm.cv_auc_mean} for n, tm in best.items()})
    params = {n: tm.best_params for n, tm in best.items()}
    return evals, table, y_te, params


def page_comparison():
    st.title("Model Comparison")
    st.markdown(DISCLAIMER, unsafe_allow_html=True)
    raw, _ = current_raw()
    df, *_ = clean(raw)
    if C.TARGET not in df:
        st.info("Active dataset has no Outcome; comparing on the default Pima dataset.")
        df, *_ = clean(load_default())
    data_key = str(pd.util.hash_pandas_object(df).sum())
    with st.spinner("Tuning 5 classifiers with 5-fold CV (first run ≈ 30–60 s, then cached)…"):
        evals, table, y_te, params = full_comparison(data_key, df)
    t1, t2, t3 = st.tabs(["Classification", "Outlier detection", "Clustering"])
    with t1:
        cols = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "PR_AUC", "CV_AUC", "TP", "FP", "TN", "FN"]
        show = table[cols].round(4)
        st.dataframe(show.style.highlight_max(subset=cols[:8], color="#cce3fd")
                     .format("{:.3f}", subset=cols[:8]), width="stretch")
        st.caption("Tuned by 5-fold stratified CV on the training split (ROC-AUC); evaluated once on the 20 % test split. "
                   f"Best params: {params}")
        a, b = st.columns(2)
        cd = E.curves(evals, y_te)
        with a:
            fig_out(V.roc_curves(cd))
        with b:
            fig_out(V.pr_curves(cd, float(y_te.mean())))
        fig_out(V.metric_bars(table))
        st.markdown(f"**Highest Recall:** {table['Recall'].idxmax()} ({table['Recall'].max():.3f}) · "
                    f"**Highest ROC-AUC:** {table['ROC_AUC'].idxmax()} ({table['ROC_AUC'].max():.3f}) · "
                    f"**Highest F1:** {table['F1'].idxmax()} ({table['F1'].max():.3f})")
        csv_download(show.reset_index(), "Download comparison table (CSV)", "classification_comparison.csv", "dl_cmp")
    with t2:
        tab, res = O.compare_methods(df[C.FEATURES])
        st.dataframe(tab, width="stretch", hide_index=True)
        fig_out(V.outlier_method_comparison(tab))
        st.markdown("**Agreement between methods (Jaccard index of flagged records)**")
        st.dataframe(res["_agreement"], width="stretch")
        csv_download(tab, "Download outlier comparison (CSV)", "outlier_comparison.csv", "dl_ocmp")
    with t3:
        k = st.slider("K for comparison", 2, 8, 3, key="cmp_k")
        imp = imputed(df)
        cc = K.compare_methods(imp, k)
        st.dataframe(cc, width="stretch", hide_index=True)
        st.caption("SSE and silhouette are computed in each run's own feature space: compare methods within a scaling, "
                   "not across scalings. ARI = agreement between K-Means and hierarchical labels.")
        X = K.prepare_matrix(imp, "standard")
        lk = K.relabel_by_glucose(imp, K.run_kmeans(X, k)[0])
        la = K.relabel_by_glucose(imp, K.run_agglomerative(X, k)[0])
        coords, var = K.pca_2d(X)
        fig_out(V.pca_side_by_side(coords, {f"K-Means (K={k})": lk, f"Hierarchical (K={k})": la}, var))
        csv_download(cc, "Download clustering comparison (CSV)", "clustering_comparison.csv", "dl_ccmp")


ROUTES = dict(zip(PAGES, [page_dashboard, page_explorer, page_classification, page_outliers,
                          page_clustering, page_comparison]))
try:
    ROUTES[page]()
except P.SchemaError as exc:
    st.error(str(exc))
except Exception as exc:  # noqa: BLE001 - show a readable message instead of a stack trace
    st.error(f"Something went wrong on this page: {exc}")
    st.caption("Try reloading the default dataset on the Data Explorer page.")
active_slot.caption(f"**Active data:** {current_raw()[1]}")
