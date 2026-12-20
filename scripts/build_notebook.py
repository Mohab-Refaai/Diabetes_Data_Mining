"""Generate notebooks/Diabetes_Data_Mining.ipynb from the cell list below.

The notebook is the reproducible analysis: run it top-to-bottom (or run
scripts/run_all.py) and every figure, table and model in outputs/ is rebuilt.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


# =====================================================================
md(r"""
# Diabetes Risk Analysis & Patient Segmentation Using Data Mining Techniques

**Domain:** Healthcare analytics  **Dataset:** Pima Indians Diabetes Database (768 records, 9 columns)
**Techniques:** Outlier detection (SD, IQR, Z-score) · Classification (LR, KNN, DT, RF, SVM) · Clustering (K-Means, Agglomerative)

> **Educational tool, not a medical device.** Predictions and "risk bands" are model scores from a small,
> population-specific research dataset. They are not clinically validated risk estimates and must not be used for diagnosis.

**Notebook map:** Part 1 Understanding → Part 2 Cleaning → Part 3 Visualisation → Part 4 Data-mining models (A outliers, B classification, C clustering) → Part 5 Comparison → Summary.
""")

code(r"""
# ---- setup: paths, imports, seeds ------------------------------------------------
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
from IPython.display import display, Markdown

from src import config as C
from src import preprocessing as P, visualization as V, outlier_detection as O
from src import classification as M, evaluation as E, clustering as K

C.ensure_dirs()
np.random.seed(C.RANDOM_STATE)
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
RESULTS = {}            # collected numbers -> outputs/tables/results_summary.json
def save_table(df, name, index=True):
    df.to_csv(C.TABLES / f"{name}.csv", index=index); return df
print("Project root:", ROOT)
""")

# ===================================================================== PART 1
md(r"""
# Part 1 — Dataset Understanding and Problem Definition

## 1.1 The healthcare problem
Type 2 diabetes is often undiagnosed for years; earlier identification of people with a high-risk profile allows
lifestyle intervention and confirmatory testing. Routine measurements (glucose, BMI, age, family history) carry signal about this risk.

## 1.2 Real-world objective of this project
1. Find which medical/demographic features are associated with diabetes.
2. **Classify** patients as diabetic / non-diabetic and output a model probability with illustrative risk bands.
3. **Segment** patients into groups with similar profiles (clustering).
4. **Detect unusual measurements** (outlier detection) that deserve a data-quality or clinical double-check.
5. Compare algorithms and expose their strengths and weaknesses; ship an interactive GUI.

## 1.3 Dataset source
Originally from the US National Institute of Diabetes and Digestive and Kidney Diseases (Smith et al., 1988), distributed by the UCI ML repository / Kaggle.
The file used here was downloaded from the headed CSV mirror and **cross-checked value-for-value** against an independent header-less mirror (see the cell below).
All records are **females of Pima Indian heritage, aged ≥ 21**, from Arizona, USA.
""")

code(r"""
for k, v in C.DATASET_SOURCES.items():
    print(f"{k:35s} {v}")
raw = P.load_raw(C.RAW_CSV)
mirror = P.load_raw(C.DATA_RAW / "pima-indians-diabetes.data.csv")
print("\nShape (headed CSV):", raw.shape, "| shape (mirror):", mirror.shape)
print("Mirrors identical:", np.allclose(raw.values, mirror.values))
RESULTS["dataset"] = {"rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
                      "mirrors_identical": bool(np.allclose(raw.values, mirror.values))}
""")

md("## 1.4 Initial inspection: `head()`, `shape`, `info()`, `describe()`, `value_counts()`")
code("display(raw.head(10))\nprint('shape =', raw.shape)")
code("raw.info()")
code("display(raw.describe().T.round(2))")
code(r"""
vc = raw[C.TARGET].value_counts().rename(index=C.CLASS_NAMES)
display(pd.DataFrame({"count": vc, "percent": (100 * vc / vc.sum()).round(2)}))
RESULTS["class_counts"] = {k: int(v) for k, v in vc.items()}
""")

md("## 1.5 Feature dictionary")
code(r"""
fd = pd.DataFrame({"description": C.FEATURE_DESCRIPTIONS,
                   "dtype": raw.dtypes.astype(str),
                   "role": pd.Series(["input feature"] * 8 + ["target (never a model input)"], index=C.FEATURES + [C.TARGET])})
display(fd)
""")

md(r"""
**Observations.** 768 rows × 9 columns, all numeric (7 integer, 2 float), no categorical columns and no ID column.
`describe()` already shows the main data-quality issue: **minimum = 0 for Glucose, BloodPressure, SkinThickness, Insulin and BMI**,
which is physiologically impossible for a living patient. The target is imbalanced (≈ 65 % / 35 %), so accuracy alone would be misleading.

## 1.6 Why these three data-mining techniques fit
| Technique | Question it answers here | Why appropriate |
|---|---|---|
| **Classification** | Is this patient diabetic? With what model probability? | A labelled binary target (`Outcome`) exists → supervised learning. |
| **Clustering** | Which patients have similar profiles? | Unsupervised segmentation finds groups without using the label, useful for describing sub-populations. |
| **Outlier detection** | Which measurements are unusual or possibly erroneous? | Medical data contain entry errors and genuine extremes; flagging them supports data quality review. |

## 1.7 Limitations of the dataset (stated up-front)
* **Specific population:** only Pima Indian women aged ≥ 21. Results do not generalise to men, children, or other ethnic groups.
* **Small sample:** 768 records (≈ 154 in the test set) → metric estimates carry several points of uncertainty.
* **Heavy missingness hidden as zeros:** ~49 % of Insulin and ~30 % of SkinThickness are unrecorded.
* **Label definition:** diabetes within 5 years (WHO 1985 criteria); data collected decades ago.
* **No time axis:** rows are not ordered in time.
""")

# ===================================================================== PART 2
md(r"""
# Part 2 — Data Cleaning and Preprocessing
Principle used throughout: **stateless** fixes (trimming, zero→NaN, duplicate removal) are applied to the whole table;
**stateful** steps (imputation medians, scaler statistics) are fitted **inside a pipeline on the training split only** for supervised models,
so no test information leaks into training.

## 2.1 Inconsistent data (5.6): whitespace, categorical normalisation, data types
""")
code(r"""
clean0 = P.clean_inconsistent(raw)
print("Column names after strip:", list(clean0.columns))
print("Object (text) columns:", list(clean0.select_dtypes("object").columns) or "none -> no categorical normalisation needed")
print("All numeric:", all(pd.api.types.is_numeric_dtype(t) for t in clean0.dtypes))
""")

md("## 2.2 Missing values (5.1)\n### Explicit missing values (`isnull()`)")
code(r"""
miss_explicit = P.missing_summary(raw)
display(miss_explicit.T)
print("Explicit NaN cells:", int(raw.isnull().sum().sum()))
""")
md(r"""
`isnull()` reports **zero** missing values — but that is misleading. Zeros encode "not measured" in five columns.

### Hidden missing values: zeros
**Decision rule:** a zero is treated as missing only where zero is physiologically impossible
(Glucose, BloodPressure, SkinThickness, Insulin, BMI). **Pregnancies = 0 is valid** (never pregnant) and is kept. Age and DPF have no zeros.
""")
code(r"""
zt = save_table(P.zero_summary(raw), "zero_value_audit", index=False)
display(zt)
""")
code(r"""
df, log = P.clean_dataset(raw)          # strip, irrelevant cols, duplicates, zero->NaN, plausibility
miss_after = save_table(log.missing_after_zero_fix, "missing_after_zero_to_nan")
display(miss_after.T)
V.missing_bar(miss_after.drop(index=C.TARGET), "Missing values after converting impossible zeros to NaN", save="02_missing_bar")
plt.show()
V.missing_matrix(df, save="02_missing_matrix"); plt.show()
RESULTS["missing_pct"] = miss_after["missing_pct"].drop(C.TARGET).to_dict()
""")
md(r"""
**Interpretation.** Insulin (~49 %) and SkinThickness (~30 %) are heavily missing; BloodPressure (~4.6 %), BMI (~1.4 %) and Glucose (~0.7 %) lightly.
The missingness map shows Insulin and SkinThickness are frequently missing **together** (same rows), typical of a test that was simply not performed.
Dropping incomplete rows would discard about half of the data, so we **impute**.

### Imputation strategy (mean vs median, chosen statistically)
Rule: **median** when |skewness| ≥ 0.5 (robust to the long right tails of Insulin, SkinThickness, BMI, Age, DPF); **mean** only when the distribution is roughly symmetric.
For classification the rule and the imputer are fitted on the training split only (inside the pipeline).
""")
code(r"""
skew_tab = pd.DataFrame({"skewness": df[C.FEATURES].skew().round(3),
                         "strategy": pd.Series(P.choose_imputation_strategy(df))})
display(save_table(skew_tab, "imputation_strategy"))
""")
md(r"""
Only **BloodPressure** is close to symmetric (|skew| < 0.5) → mean; every other feature is right-skewed → median.
Indicator columns for missingness were considered but not added, to keep the 8-feature input schema required by the GUI.
""")

md("## 2.3 Remove irrelevant features (5.2)")
code(r"""
found = P.find_irrelevant_columns(raw)
print("ID-like columns:", found["id_like"] or "none")
print("Constant columns:", found["constant"] or "none")
print("Columns dropped:", log.dropped_columns or "none")
print("Unique values per column:"); display(raw.nunique().to_frame("n_unique").T)
""")
md("""No ID-like or constant column exists, and all eight features are medically meaningful, so **nothing is removed**.
`Outcome` is kept as the target but is never an input to classifiers or clustering.""")

md("## 2.4 Duplicates (5.3)")
code(r"""
n_dup = int(raw.duplicated().sum())
print("Duplicate rows found:", n_dup)
print("Records before:", log.n_raw, "| after duplicate removal:", log.n_after_duplicates)
RESULTS["duplicates"] = n_dup
""")
md("No exact duplicates exist, so all 768 records are retained.")

md(r"""
## 2.5 Outlier investigation and treatment (5.4)
We separate **impossible values** (data errors → corrected) from **valid but unusual values** (real patients → retained).
""")
code(r"""
V.boxplots(raw, "Raw data boxplots (zeros still present)", save="02_boxplots_raw"); plt.show()
plaus = save_table(log.plausibility, "plausibility_check", index=False)
display(plaus)
""")
md(r"""
**Interpretation.**
* In the raw boxplots, the "outliers" at **0** for Glucose, BloodPressure, SkinThickness, Insulin and BMI are the **impossible zeros** → already converted to NaN and imputed (corrected, not deleted).
* After that, every value lies inside broad physiological plausibility limits (`n_implausible = 0` everywhere): e.g. BloodPressure 24 mm Hg, Insulin 846 µU/mL, SkinThickness 99 mm and 17 pregnancies are extreme but **possible**.
* Therefore **no records are removed**. Valid extremes carry real clinical information (very high glucose is exactly what we want the model to learn from).
  They are flagged and studied with three statistical detectors in Part 4-A rather than deleted.
""")
code(r"""
imp = P.impute_full(df)                       # imputed table for EDA / outliers plots / clustering
V.boxplots_before_after(raw, imp, save="02_boxplots_before_after"); plt.show()
iqr_counts = O.iqr_method(df[C.FEATURES]).per_feature_counts()
print("IQR-flagged values per feature after cleaning (retained, not removed):"); print(iqr_counts.to_string())
""")
md(r"""
**Interpretation.** After cleaning, the zero spikes disappear and the lower whiskers move to realistic values. Imputation compresses the
Insulin and SkinThickness boxes toward their medians (many identical imputed values) — a known side-effect that slightly understates their variance.
Remaining points beyond the whiskers are real high readings and are kept.

## 2.6 Encoding (5.8)
All eight inputs are already numeric measurements on meaningful scales; the target is already 0/1. There are **no categorical variables**, so
Label/One-Hot encoding is unnecessary. Encoding numeric features would add no information and could destroy their ordering.
""")
code(r"""
print("Categorical columns:", list(df.select_dtypes(exclude="number").columns) or "none")
print("Target values:", sorted(df[C.TARGET].unique()))
""")

md("## 2.7 Logical arrangement (5.7): samples in rows, features in columns, clean index")
code(r"""
assert list(df.columns) == C.FEATURES + [C.TARGET]
assert df.index.equals(pd.RangeIndex(len(df))) and df.index.is_unique
print("Rows = patients:", len(df), "| Columns = 8 features + target:", df.shape[1])
print("Index: RangeIndex 0..", len(df) - 1, "unique =", df.index.is_unique)
""")

md(r"""
## 2.8 Scaling (5.5)
Three versions are created and saved: **unscaled cleaned**, **StandardScaler** (mean 0, SD 1) and **MinMaxScaler** ([0, 1]).
These full-table versions are for exploration and clustering (unsupervised, no label → no target leakage).
For classifiers, scaling is refitted on the training folds inside each pipeline.
""")
code(r"""
versions = P.scaled_versions(imp)
df.to_csv(C.DATA_PROCESSED / "diabetes_cleaned_with_nan.csv", index=False)
imp.to_csv(C.DATA_PROCESSED / "diabetes_cleaned_imputed.csv", index=False)
for name, v in versions.items():
    v.assign(Outcome=imp[C.TARGET].values).to_csv(C.DATA_PROCESSED / f"diabetes_{name}.csv", index=False)
display(pd.concat({k: v.describe().loc[["mean", "std", "min", "max"]].round(2) for k, v in versions.items()}))
print("Saved to", C.DATA_PROCESSED)
""")
md("Unscaled features span very different ranges (DPF ≈ 0–2.4 vs Insulin ≈ 14–846). Distance-based methods (KNN, SVM, K-Means) would be dominated by Insulin without scaling; the measured effect is in Part 5.")

md(r"""
## 2.9 Train/test split (leakage control)
Stratified 80/20 split, `random_state=42`. The split is made on the **cleaned-but-not-imputed** table; imputation and scaling are learned from the training rows only.
""")
code(r"""
X_train, X_test, y_train, y_test = P.split_xy(df)
print("Train:", X_train.shape, "diabetic share %.3f" % y_train.mean())
print("Test: ", X_test.shape, "diabetic share %.3f" % y_test.mean())
assert set(X_train.index).isdisjoint(X_test.index)
assert C.TARGET not in X_train.columns
RESULTS["split"] = {"train": int(len(X_train)), "test": int(len(X_test)),
                    "train_pos_rate": float(y_train.mean()), "test_pos_rate": float(y_test.mean())}
""")

# ===================================================================== PART 3
md(r"""
# Part 3 — Data Visualisation
All figures are saved in `outputs/figures/`. Non-diabetic = **blue (circle)**, Diabetic = **orange (triangle)**.

### 3.1 Line plot — not applicable
The dataset has **no timestamp or time-series feature**; row order is not time. Drawing a line through patients in row order would invent a trend.
So no line plot of the data is produced; the placeholder figure below documents this decision. (Line charts are used later where the x-axis is genuinely ordered — the elbow curve over K.)
""")
code("V.line_plot_not_applicable(save='03_line_plot_not_applicable'); plt.show()")

md("### 3.2 Bar chart and 3.5 Pie chart — class distribution")
code("V.class_bar(df[C.TARGET], save='03_class_bar'); plt.show()\nV.class_pie(df[C.TARGET], save='03_class_pie'); plt.show()")
md("**Interpretation.** 500 non-diabetic (65.1 %) vs 268 diabetic (34.9 %). The imbalance means a model that always predicts 'non-diabetic' already scores 65 % accuracy — the baseline every model must beat, and the reason we stratify, use class weights and report Recall/F1/AUC.")

md("### 3.3 Histograms of all features (after cleaning, before imputation), by Outcome")
code("V.histograms(df, hue=df[C.TARGET], save='03_histograms_by_outcome'); plt.show()")
md("**Interpretation.** Glucose shows the clearest class separation: diabetic patients are shifted to higher values. BMI and Age are also shifted upward for diabetics. Insulin, DPF, Age and Pregnancies are strongly right-skewed (skew > 1), which justified median imputation. BloodPressure is the most symmetric feature.")

md("### 3.4 Q-Q plots")
code("V.qq_plots(df, save='03_qq_plots'); plt.show()")
md("**Interpretation.** Glucose follows the normal reference line closely in the middle with a slightly light lower tail. Insulin bends sharply upward (heavy right tail, far from normal) and BMI shows a mild right tail. This confirms that normal-theory rules (SD/Z-score) will behave differently on Insulin than on Glucose, motivating the robust IQR comparison in Part 4-A.")

md("### 3.6 Boxplots before and after cleaning — shown in Part 2.5 (`02_boxplots_raw.png`, `02_boxplots_before_after.png`).")

md("### 3.7 Scatter plot: Glucose vs BMI coloured by Outcome")
code("V.scatter_glucose_bmi(imp, imp[C.TARGET], save='03_scatter_glucose_bmi'); plt.show()")
md("**Interpretation.** Diabetic patients concentrate in the upper-right (Glucose > ~125 mg/dL and BMI > ~30). The classes overlap heavily in the middle, so no single line separates them perfectly — an early hint that accuracy will be well below 100 %.")

md("### 3.8 Bubble plot: Glucose vs BMI, bubble size = Age")
code("V.bubble_plot(imp, imp[C.TARGET], 'Age', save='03_bubble_glucose_bmi_age'); plt.show()")
md("**Interpretation.** Large bubbles (older patients) are more frequent among the diabetic triangles at high glucose, showing that Age adds information beyond Glucose and BMI.")

md("### 3.10 Correlation heatmap")
code(r"""
V.correlation_heatmap(imp, save='03_correlation_heatmap'); plt.show()
corr_t = imp.corr()[C.TARGET].drop(C.TARGET).sort_values(ascending=False)
display(save_table(corr_t.round(3).to_frame("r_with_Outcome"), "correlation_with_outcome"))
RESULTS["corr_with_outcome"] = corr_t.round(3).to_dict()
""")
md("**Interpretation.** Glucose has the strongest linear association with Outcome, followed by BMI, Age and Pregnancies. Age–Pregnancies and BMI–SkinThickness are the strongest feature pairs (moderate, r ≈ 0.54 and ≈ 0.54), so multicollinearity is mild and no feature needs to be dropped. Correlation captures only linear association.")

md("### 3.11 Pairplot of key features")
code("V.pairplot(imp, imp[C.TARGET], save='03_pairplot'); plt.show()")
md("**Interpretation.** The diagonal densities repeat the Glucose shift; off-diagonal panels show no pair of features that separates the classes cleanly, supporting multi-feature models.")
md("### 3.9 Outlier-score histograms with threshold lines — see Part 4-A.")

# ===================================================================== PART 4A
md(r"""
# Part 4 — Data Mining Models
## A. Outlier detection (univariate, statistical)
Run on the cleaned table **before imputation** (imputed values are not real measurements, so they must not be judged as outliers).

| Method | Rule (per feature) | Default threshold |
|---|---|---|
| **Standard Deviation** | flag if x < μ − k·σ or x > μ + k·σ | k = 2 |
| **IQR (Tukey fences)** | flag if x < Q1 − k·IQR or x > Q3 + k·IQR, IQR = Q3 − Q1 | k = 1.5 |
| **Z-score** | z = (x − μ)/σ; flag if \|z\| > t | t = 3 |

A record is flagged when any of its eight values is flagged; its **outlier score** is the largest per-feature deviation
(|z| for SD/Z-score, distance beyond the nearest fence in IQR units for IQR). All thresholds are function arguments (configurable; the GUI exposes sliders).
*Note:* the SD method and the Z-score are the same rule when k = t; they are kept as separate configurable methods (k = 2 vs t = 3) as required, and a robust **modified Z-score** (median/MAD) is also available in code.
""")
code(r"""
X_out = df[C.FEATURES]
out_table, out_res = O.compare_methods(X_out)
display(save_table(out_table, "outlier_method_comparison", index=False))
display(Markdown("**Agreement between methods (Jaccard index of flagged records)**"))
display(save_table(out_res["_agreement"], "outlier_method_agreement"))
RESULTS["outliers"] = out_table[["method", "threshold", "flagged_records", "flagged_pct"]].to_dict("records")
""")
code(r"""
for name in ["Standard Deviation", "IQR", "Z-Score"]:
    r = out_res[name]
    extra = {"Standard Deviation": {"k = 3": 3.0}, "Z-Score": {"t = 2": 2.0}, "IQR": {"k = 3 (extreme)": 3.0}}[name]
    V.outlier_score_hist(r, save=f"04A_outlier_score_{name.replace(' ', '_').lower()}", extra_lines=extra); plt.show()
""")
code(r"""
V.outlier_method_comparison(out_table, save="04A_outlier_method_comparison"); plt.show()
V.outlier_scatter(df, out_res["IQR"], "Glucose", "Insulin", save="04A_outlier_scatter_iqr"); plt.show()
""")
code(r"""
display(Markdown("**Top 10 most unusual records (IQR score)**"))
top_iqr = out_res["IQR"].flagged_records(df).head(10)
display(top_iqr)
save_table(out_res["IQR"].flagged_records(df), "outliers_flagged_iqr")
save_table(out_res["Z-Score"].flagged_records(df), "outliers_flagged_zscore")
save_table(out_res["Standard Deviation"].flagged_records(df), "outliers_flagged_std")
sens = pd.DataFrame([{"method": n, "threshold": t, "flagged_pct": O.run_method(n, X_out, t).pct_flagged}
                     for n, ts in {"Standard Deviation": [1.5, 2, 2.5, 3], "IQR": [1.0, 1.5, 2.0, 3.0],
                                   "Z-Score": [2, 2.5, 3, 3.5]}.items() for t in ts])
display(Markdown("**Threshold sensitivity**")); display(save_table(sens.pivot(index="threshold", columns="method", values="flagged_pct"), "outlier_threshold_sensitivity"))
display(Markdown("**Exploratory only — diabetes share among flagged vs non-flagged (IQR)**"))
display(O.outcome_crosstab(out_res["IQR"], df[C.TARGET]))
""")
md(r"""
**Interpretation.**
* The three methods differ mainly by **strictness**: SD (k = 2) flags roughly a quarter of records, IQR (k = 1.5) about one in ten, Z-score (t = 3) about one in twenty. Every Z-score-flagged record is also flagged by SD (a stricter threshold on the same rule), which the agreement matrix shows.
* **Which features drive the flags differs by method** (see the per-feature table): IQR mostly flags the long right tails of **DiabetesPedigreeFunction, Insulin and BloodPressure**, whereas the SD rule with k = 2 flags many **Age, Glucose and DPF** values — with k = 2 about 5 % of even a perfectly normal variable falls outside the band, so SD(k = 2) flags many ordinary readings. On skewed data the mean/SD rules are also distorted by the tail itself; IQR fences, based on quartiles, are more robust.
* The highest-scoring records (e.g. Insulin 846, SkinThickness 99, DPF > 2) are **plausible but rare** values; they are candidates for **manual verification**, not deletion.
* The Outcome cross-tab is descriptive only: being an outlier does **not** mean being diabetic — outlier detection and disease classification are different tasks.

**Limitations of univariate detection.** Each feature is judged alone, so an unusual **combination** (e.g. high insulin with low glucose) is missed; thresholds are arbitrary conventions;
normal-theory rules assume symmetry that Insulin and DPF violate; and with 8 features tested per record, some flags arise by chance (multiple testing). Multivariate methods (Mahalanobis distance, Isolation Forest, LOF) would address these and are listed as future work.
""")

# ===================================================================== PART 4B
md(r"""
## B. Classification
* **Input** X = the 8 cleaned features (with NaN for unrecorded values); **target** y = Outcome. `Outcome` is never in X.
* **Pipeline** per model: `ColumnTransformer(SimpleImputer mean/median)` → `Scaler` (StandardScaler for LR, KNN, SVM; none for trees) → classifier. Everything is fit on training folds only.
* **Imbalance:** `class_weight="balanced"` for LR, Decision Tree, Random Forest and SVM; KNN uses distance-weighted votes (tuned). Stratified splits/folds keep the 35 % prevalence everywhere.
* **Consistent outputs:** for every model the predicted class equals *p* ≥ 0.5. For SVM this is enforced explicitly (`ProbabilitySVC`), because scikit-learn's SVC otherwise predicts from its weighted decision function while its probabilities come from a separate Platt calibration, and the two can disagree.
* **Tuning:** `GridSearchCV`, 5-fold stratified CV on the training set, scoring = ROC-AUC (threshold-independent). The test set is used **once** for final evaluation.
* **Baseline:** majority-class `DummyClassifier` — any useful model must beat it.
""")
code(r"""
import time
t0 = time.time()
best = M.tune_all(X_train, y_train)
baseline = M.baseline_model(X_train, y_train)
print(f"Tuning finished in {time.time() - t0:.1f}s")
tune_tab = pd.DataFrame([{"model": n, "scaling": tm.scaling, "best_params": tm.best_params,
                          "cv_auc_mean": round(tm.cv_auc_mean, 4), "cv_auc_std": round(tm.cv_auc_std, 4)}
                         for n, tm in best.items()])
display(save_table(tune_tab, "classification_cv_tuning", index=False))
""")
code(r"""
models = {n: tm.pipeline for n, tm in best.items()}
evals = {n: E.evaluate_model(m, X_test, y_test) for n, m in models.items()}
evals_with_base = {"Baseline (majority)": E.evaluate_model(baseline, X_test, y_test), **evals}
cv_extra = {n: {"CV_AUC": round(tm.cv_auc_mean, 4)} for n, tm in best.items()}
cmp = E.comparison_table(evals_with_base, cv_extra)
cols = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "PR_AUC", "CV_AUC", "TP", "FP", "TN", "FN"]
cmp = cmp[cols]
display(save_table(cmp.round(4), "classification_comparison"))
RESULTS["classification"] = cmp.round(4).reset_index().to_dict("records")
""")
code(r"""
for n, e in evals.items():
    print(f"===== {n} =====\n{e['report_text']}")
    pd.DataFrame(e["report"]).T.round(4).to_csv(C.TABLES / f"classification_report_{n.lower().replace(' ', '_')}.csv")
""")
code(r"""
V.confusion_matrices(evals, save="04B_confusion_matrices"); plt.show()
cd = E.curves(evals, y_test)
V.roc_curves(cd, save="04B_roc_curves"); plt.show()
V.pr_curves(cd, prevalence=float(y_test.mean()), save="04B_pr_curves"); plt.show()
V.metric_bars(cmp.drop(index="Baseline (majority)"), save="04B_metric_comparison_bars"); plt.show()
""")
md("### Interpretation: feature importance and coefficients")
code(r"""
for n in ["Random Forest", "Decision Tree"]:
    fi = M.feature_importance(models[n])
    save_table(fi.round(4).to_frame("importance"), f"feature_importance_{n.lower().replace(' ', '_')}")
    V.feature_importance_plot(fi, f"{n}: feature importance", save=f"04B_feature_importance_{n.lower().replace(' ', '_')}"); plt.show()
coefs = M.logistic_coefficients(models["Logistic Regression"])
display(save_table(coefs.round(4), "logistic_regression_coefficients"))
V.coefficient_plot(coefs, save="04B_logreg_coefficients"); plt.show()
""")
md(r"""
### Decision-threshold trade-off and illustrative risk bands
The default decision threshold is 0.5. Lowering it catches more diabetics (higher Recall, fewer false negatives) at the cost of more false alarms.
Risk bands map the model probability *p* to **Low (p < 0.30)**, **Moderate (0.30 ≤ p < 0.60)**, **High (p ≥ 0.60)**. These cut-offs are illustrative model-score bands chosen for readability — **not** validated clinical categories.
""")
code(r"""
# the model with the best cross-validated AUC is the 'selected' model (chosen on training CV, not on the test set)
selected = max(best, key=lambda n: best[n].cv_auc_mean)
print("Selected model (highest CV AUC on training folds):", selected)
thr = E.threshold_table(y_test, evals[selected]["y_proba"])
display(save_table(thr.round(4), "threshold_tradeoff_selected_model", index=False))
pred_test = M.predict_with_bands(models[selected], X_test).assign(actual=y_test.values)
band = pd.crosstab(pred_test["risk_band"], pred_test["actual"].map(C.CLASS_NAMES)).reindex(["Low", "Moderate", "High"])
band["diabetic_share_%"] = (100 * band["Diabetic"] / band.sum(axis=1)).round(1)
display(Markdown("**Risk band vs actual outcome on the test set (selected model)**")); display(save_table(band, "risk_band_vs_actual"))
save_table(pred_test, "test_predictions_selected_model")
RESULTS["selected_model"] = selected
RESULTS["threshold_tradeoff"] = thr.round(4).to_dict("records")
RESULTS["risk_band_table"] = band.reset_index().to_dict("records")
""")
code(r"""
# persist every fitted pipeline (imputer + scaler + model) for the GUI / reuse
paths = {n: M.save_model(m, n) for n, m in models.items()}
json.dump({"selected": selected, "models": {n: Path(p).name for n, p in paths.items()},
           "features": C.FEATURES, "risk_bands": C.RISK_BANDS,
           "best_params": {n: {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in tm.best_params.items()} for n, tm in best.items()}},
          open(C.MODELS / "model_manifest.json", "w"), indent=2)
reloaded = M.load_model(selected)
assert np.allclose(reloaded.predict_proba(X_test)[:, 1], evals[selected]["y_proba"])
print("Saved models:", list(paths.values())); print("Reload check passed.")
""")
code(r"""
# verify the metric calculations by hand for the selected model
e = evals[selected]; m = e["metrics"]; tp, fp, tn, fn = m["TP"], m["FP"], m["TN"], m["FN"]
manual = {"Accuracy": (tp + tn) / (tp + tn + fp + fn), "Precision": tp / (tp + fp), "Recall": tp / (tp + fn)}
manual["F1"] = 2 * manual["Precision"] * manual["Recall"] / (manual["Precision"] + manual["Recall"])
for k, v in manual.items():
    assert abs(v - m[k]) < 1e-12, k
    print(f"{k:9s} sklearn={m[k]:.4f} manual={v:.4f}  OK")
# AUC by the rank (Mann-Whitney) definition
p = e["y_proba"]; pos, neg = p[y_test.values == 1], p[y_test.values == 0]
auc_manual = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
assert abs(auc_manual - m["ROC_AUC"]) < 1e-12
print(f"ROC_AUC   sklearn={m['ROC_AUC']:.4f} manual={auc_manual:.4f}  OK")
""")

# ===================================================================== PART 4C
md(r"""
## C. Clustering (patient segmentation)
* Inputs: the 8 **imputed** features only — `Outcome` is **excluded** (asserted below).
* Main analysis on **StandardScaler** features; unscaled runs are compared in Part 5.
* K-Means (k-means++, 20 initialisations, `random_state=42`) and Agglomerative clustering (Ward linkage).
* K is scanned from 2 to 10 with SSE (elbow) and silhouette.
""")
code(r"""
X_clu = K.prepare_matrix(imp, "standard")
assert X_clu.shape[1] == len(C.FEATURES) and C.TARGET not in C.FEATURES
km_scan = save_table(K.kmeans_scan(X_clu).round(4), "kmeans_k_scan", index=False)
ag_scan = save_table(K.agglomerative_scan(X_clu).round(4), "agglomerative_k_scan", index=False)
K_CHOSEN = K.choose_k(km_scan)
print("Chosen K:", K_CHOSEN)
display(pd.concat({"K-Means": km_scan.set_index("k"), "Hierarchical (Ward)": ag_scan.set_index("k")}, axis=1))
V.elbow_silhouette(km_scan, K_CHOSEN, "K-Means", save="04C_kmeans_elbow_silhouette"); plt.show()
V.elbow_silhouette(ag_scan, K_CHOSEN, "Hierarchical (Ward)", save="04C_hierarchical_sse_silhouette"); plt.show()
RESULTS["k_chosen"] = K_CHOSEN
""")
md(r"""
**Choosing K.** The elbow curve has no sharp bend (SSE decreases smoothly), and the silhouette is highest at K = 2 with K = 3 practically tied (difference ≈ 0.001).
Rule used (`clustering.choose_k`): among K whose silhouette is within 0.01 of the best, take the largest → **K = 3**, which gives more informative segments at no real loss of separation.
For Ward clustering alone the silhouette peaks at K = 4 (≈ 0.14), but stays below every K-Means value; K = 3 is used for both methods so that they can be compared like-for-like.
Silhouette values around 0.2 indicate **weak, overlapping cluster structure** — patients form a continuum rather than well-separated groups. This is stated as a limitation.
""")
code(r"""
lab_km, km_model = K.run_kmeans(X_clu, K_CHOSEN)
lab_ag, _ = K.run_agglomerative(X_clu, K_CHOSEN)
lab_km = K.relabel_by_glucose(imp, lab_km); lab_ag = K.relabel_by_glucose(imp, lab_ag)
coords, var = K.pca_2d(X_clu)
V.pca_side_by_side(coords, {f"K-Means (K={K_CHOSEN})": lab_km, f"Hierarchical Ward (K={K_CHOSEN})": lab_ag}, var,
                   save="04C_pca_clusters"); plt.show()
V.cluster_sizes({"K-Means": lab_km, "Hierarchical": lab_ag}, save="04C_cluster_sizes"); plt.show()
Z = K.linkage_matrix(X_clu, "ward")
V.dendrogram_plot(Z, K_CHOSEN, save="04C_dendrogram"); plt.show()
""")
code(r"""
overall_mean, overall_std = imp[C.FEATURES].mean(), imp[C.FEATURES].std()
prof_km = save_table(K.cluster_profiles(imp, lab_km), "cluster_profiles_kmeans")
prof_ag = save_table(K.cluster_profiles(imp, lab_ag), "cluster_profiles_hierarchical")
display(Markdown("**K-Means cluster profiles (means, original units)**")); display(prof_km)
display(Markdown("**Hierarchical cluster profiles (means, original units)**")); display(prof_ag)
V.cluster_profile_heatmap(prof_km, overall_mean, overall_std, "K-Means cluster profiles", save="04C_profiles_kmeans"); plt.show()
V.cluster_profile_heatmap(prof_ag, overall_mean, overall_std, "Hierarchical cluster profiles", save="04C_profiles_hierarchical"); plt.show()
for k, txt in K.describe_clusters(prof_km, overall_mean, overall_std).items():
    print(f"K-Means cluster {k}: {txt}")
""")
code(r"""
# Exploratory only: Outcome is compared AFTER clustering; it was never an input.
ok_km = save_table(K.outcome_by_cluster(lab_km, imp[C.TARGET]), "cluster_vs_outcome_kmeans")
ok_ag = save_table(K.outcome_by_cluster(lab_ag, imp[C.TARGET]), "cluster_vs_outcome_hierarchical")
display(Markdown("**K-Means clusters vs Outcome**")); display(ok_km)
display(Markdown("**Hierarchical clusters vs Outcome**")); display(ok_ag)
V.cluster_outcome_bar(ok_km, "Diabetic share per K-Means cluster (post-hoc)", save="04C_cluster_outcome_kmeans"); plt.show()
pd.DataFrame({"kmeans_cluster": lab_km, "hierarchical_cluster": lab_ag}).assign(**imp).to_csv(C.TABLES / "cluster_assignments.csv", index=False)
RESULTS["clusters_kmeans"] = prof_km.reset_index().to_dict("records")
RESULTS["cluster_outcome_kmeans"] = ok_km.reset_index().to_dict("records")
""")
md(r"""
**What the K-Means clusters represent** (labels renumbered by ascending mean Glucose; read the profile table above for exact values):
* **Cluster 0 – "younger, lower-risk profile":** youngest group, fewest pregnancies, lowest glucose, BMI and blood pressure; lowest diabetic share.
* **Cluster 1 – "older, multiparous":** markedly older with many pregnancies, higher glucose and blood pressure; about half are diabetic.
* **Cluster 2 – "younger, high-BMI / high-insulin":** young but with the highest BMI, skin-fold thickness, insulin and glucose; about half are diabetic.

Clusters 1 and 2 have similar diabetic shares but **different profiles** (age/parity-driven vs adiposity/insulin-driven), something the classifier alone would not reveal.
These are descriptive segments of this dataset, not clinical phenotypes.
""")

# ===================================================================== PART 5
md("# Part 5 — Results and Model Comparison")
md("## 5.1 Classification comparison (test set, threshold 0.5)")
code(r"""
display(cmp.round(3).style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "CV_AUC"], color="#cce3fd"))
real = cmp.drop(index="Baseline (majority)")
summary = {
    "best_test_auc": (real["ROC_AUC"].idxmax(), round(real["ROC_AUC"].max(), 4)),
    "best_test_recall": (real["Recall"].idxmax(), round(real["Recall"].max(), 4)),
    "best_test_f1": (real["F1"].idxmax(), round(real["F1"].max(), 4)),
    "best_test_precision": (real["Precision"].idxmax(), round(real["Precision"].max(), 4)),
    "best_test_accuracy": (real["Accuracy"].idxmax(), round(real["Accuracy"].max(), 4)),
    "best_cv_auc": (real["CV_AUC"].idxmax(), round(real["CV_AUC"].max(), 4)),
    "auc_range": (round(real["ROC_AUC"].min(), 4), round(real["ROC_AUC"].max(), 4)),
}
for k, v in summary.items(): print(f"{k:22s} {v}")
RESULTS["classification_summary"] = summary
""")
md("## 5.2 Effect of scaling on classification (5-fold CV on training data, tuned parameters)")
code(r"""
scal = save_table(M.scaling_comparison(X_train, y_train, best), "scaling_effect_classification", index=False)
display(scal.pivot(index="model", columns="scaling", values=["cv_auc", "cv_recall"]).round(3))
V.scaling_effect_plot(scal, "cv_auc", save="05_scaling_effect_auc"); plt.show()
V.scaling_effect_plot(scal, "cv_recall", save="05_scaling_effect_recall"); plt.show()
RESULTS["scaling_classification"] = scal.to_dict("records")
""")
md(r"""
**Reading the scaling results.** Tree models split on thresholds, so rescaling does not change them. SVM is the most scale-sensitive: unscaled, the RBF kernel distance is dominated by Insulin.
Note the SVM + MinMax recall collapse: the tuned `gamma` (chosen for standardised features) is far too small for features squeezed into [0, 1], so the kernel values become almost constant (exp(-0.01·d²) ≈ 1) and nearly all Platt probabilities fall below 0.5.
Hyperparameters tuned under one scaler do not transfer automatically to another — scaling and tuning must be chosen together.
""")
md("## 5.3 Clustering: K-Means vs Hierarchical, scaled vs unscaled")
code(r"""
clu_cmp = save_table(K.compare_methods(imp, K_CHOSEN), "clustering_comparison", index=False)
display(clu_cmp)
X_raw = K.prepare_matrix(imp, "none")
lab_km_raw, _ = K.run_kmeans(X_raw, K_CHOSEN); lab_km_raw = K.relabel_by_glucose(imp, lab_km_raw)
coords_raw, var_raw = K.pca_2d(X_raw)
V.pca_side_by_side(coords_raw, {f"K-Means UNSCALED (K={K_CHOSEN}) - PCA of raw features": lab_km_raw}, var_raw, save="05_pca_unscaled_kmeans"); plt.show()
display(Markdown("**Unscaled K-Means cluster profiles**")); display(save_table(K.cluster_profiles(imp, lab_km_raw), "cluster_profiles_kmeans_unscaled"))
print("ARI between scaled and unscaled K-Means labels:", round(E.agreement(lab_km, lab_km_raw), 4))
RESULTS["clustering_comparison"] = clu_cmp.to_dict("records")
""")
md(r"""
**Why the unscaled silhouette looks "better" but is not.** SSE and silhouette are computed in each run's own feature space, so unscaled and scaled values are **not comparable**.
Without scaling, Insulin (range ≈ 14–846) dominates every distance: the clusters become essentially *insulin bands* (see the unscaled profile table), and the high silhouette simply reflects separation along one variable.
Scaled clustering uses all eight features on an equal footing and yields medically more meaningful segments.
""")
md("## 5.4 Outlier-method comparison — table and figures in Part 4-A (`outlier_method_comparison.csv`, `04A_*.png`).")
code(r"""
display(out_table[["method", "threshold", "flagged_records", "flagged_pct", "flagged_cells"]])
json.dump(RESULTS, open(C.TABLES / "results_summary.json", "w"), indent=2, default=str)
print("Saved results_summary.json")
""")
md("## 5.5 Discussion (numbers are printed by the cells above and in `results_summary.json`)")
code(r"""
s = RESULTS["classification_summary"]; b = cmp.loc["Baseline (majority)"]
sa = scal.set_index(["model", "scaling"])["cv_auc"]
lines = [
 f"* **Overall ranking.** On the held-out test set ROC-AUC ranges {s['auc_range'][0]:.3f}-{s['auc_range'][1]:.3f}; the best test AUC is {s['best_test_auc'][0]} ({s['best_test_auc'][1]:.3f}) and the best CV AUC on training folds is {s['best_cv_auc'][0]} ({s['best_cv_auc'][1]:.3f}). Differences of 0.01-0.02 AUC are within the noise of a 154-patient test set, so no single model is decisively best.",
 f"* **Baseline.** The majority-class baseline reaches accuracy {b['Accuracy']:.3f} but Recall 0 - it misses every diabetic patient. All models beat it on F1 and AUC.",
 f"* **Identifying positives (Recall).** Highest Recall: {s['best_test_recall'][0]} ({s['best_test_recall'][1]:.3f}). Highest Precision: {s['best_test_precision'][0]} ({s['best_test_precision'][1]:.3f}). For screening, a false negative (a missed diabetic) is costlier than a false alarm, so Recall is weighted above Accuracy.",
 f"* **Precision-Recall trade-off.** For {selected}, lowering the threshold from 0.5 to 0.3 changes Recall {thr.set_index('threshold').loc[0.5, 'Recall']:.3f} -> {thr.set_index('threshold').loc[0.3, 'Recall']:.3f} and Precision {thr.set_index('threshold').loc[0.5, 'Precision']:.3f} -> {thr.set_index('threshold').loc[0.3, 'Precision']:.3f} (FN {int(thr.set_index('threshold').loc[0.5, 'FN'])} -> {int(thr.set_index('threshold').loc[0.3, 'FN'])}).",
 f"* **Scaling.** SVM depends most on scaling (CV AUC {sa[('SVM','none')]:.3f} unscaled vs {sa[('SVM','standard')]:.3f} standardised), KNN gains about {sa[('KNN','standard')]-sa[('KNN','none')]:.3f} AUC, Logistic Regression changes only slightly ({sa[('Logistic Regression','none')]:.3f} vs {sa[('Logistic Regression','standard')]:.3f}), and tree models are essentially invariant to monotone rescaling (differences <= 0.001 come from tie-breaking).",
 f"* **Clustering quality.** Silhouette ~{km_scan.set_index('k').loc[K_CHOSEN, 'Silhouette']:.2f} (K-Means) vs ~{ag_scan.set_index('k').loc[K_CHOSEN, 'Silhouette']:.2f} (Ward) at K={K_CHOSEN}: K-Means gives tighter, better-separated clusters (lower SSE, higher silhouette); both indicate weak structure.",
]
display(Markdown("\n".join(lines)))
""")
md(r"""
### Strengths and weaknesses
| Technique | Strengths | Weaknesses / limitations |
|---|---|---|
| Logistic Regression | Interpretable coefficients/odds ratios; well-calibrated probabilities; fast | Linear decision boundary; needs scaling for comparable coefficients |
| KNN | No training; captures local non-linear structure | Sensitive to scaling and K; slow on large data; no class weights |
| Decision Tree | Human-readable rules; no scaling needed | High variance; shallow trees are coarse, deep trees overfit |
| Random Forest | Robust, non-linear, feature importance | Less interpretable; importances biased toward continuous features |
| SVM (RBF) | Flexible boundary; strong with scaled data | Probabilities from internal Platt calibration (class here = p ≥ 0.5 for consistency); needs scaling and tuning; slower |
| SD / Z-score outliers | Simple, interpretable thresholds | Assume normality; mean/SD distorted by the outliers themselves |
| IQR outliers | Robust to extremes and skew | Univariate; fixed k is a convention |
| K-Means | Fast, clear centroids, SSE objective | Assumes spherical clusters; must pick K; sensitive to scaling |
| Hierarchical (Ward) | Dendrogram shows structure at every K; deterministic | O(n²) memory; merges cannot be undone; less separated clusters here |

### Overall limitations
Small, single-population dataset; heavy imputation of Insulin/SkinThickness; results from one random split (CV used for tuning to reduce variance);
risk bands are illustrative; clustering structure is weak; no external validation set. **This notebook is an educational data-mining study, not a diagnostic tool.**
""")

md("# Summary of generated artefacts")
code(r"""
figs = sorted(p.name for p in C.FIGURES.glob("*.png"))
tabs = sorted(p.name for p in C.TABLES.glob("*.*"))
mods = sorted(p.name for p in C.MODELS.glob("*.*"))
print(f"{len(figs)} figures:", *figs, sep="\n  ")
print(f"\n{len(tabs)} tables:", *tabs, sep="\n  ")
print(f"\n{len(mods)} model files:", *mods, sep="\n  ")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "Diabetes_Data_Mining.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
