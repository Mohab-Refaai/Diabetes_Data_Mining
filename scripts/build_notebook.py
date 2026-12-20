"""Generate notebooks/Diabetes_Data_Mining.ipynb from the cell list below.

The notebook is the reproducible analysis: run it top-to-bottom (or run
scripts/run_all.py) and every figure, table and model in outputs/ is rebuilt.

Every code cell is preceded by a short "What this cell does" note, and every
code statement carries a comment explaining it.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s, what):
    """Add a 'What this cell does' note, then the (commented) code cell."""
    cells.append(nbf.v4.new_markdown_cell(f"> **What this cell does:** {what.strip()}"))
    cells.append(nbf.v4.new_code_cell(s.strip()))


# =====================================================================
md(r"""
# Diabetes Risk Analysis & Patient Segmentation Using Data Mining Techniques

**Domain:** Healthcare analytics  **Dataset:** Pima Indians Diabetes Database (768 records, 9 columns)
**Techniques:** Outlier detection (SD, IQR, Z-score) · Classification (LR, KNN, DT, RF, SVM) · Clustering (K-Means, Agglomerative)

> **Educational tool, not a medical device.** Predictions and "risk bands" are model scores from a small,
> population-specific research dataset. They are not clinically validated risk estimates and must not be used for diagnosis.

**Notebook map:** Part 1 Understanding → Part 2 Cleaning → Part 3 Visualisation → Part 4 Data-mining models (A outliers, B classification, C clustering) → Part 5 Comparison → Part 6 Final results tables → Summary.

**How to read this notebook:** every code cell has a *What this cell does* note above it, and every line of code has a comment.
The reusable logic lives in the `src/` package (shared with the Streamlit GUI), so the GUI and the notebook always compute the same numbers.

**Live GUI:** https://diabetes-data-mining.streamlit.app  ·  **Source code:** https://github.com/Mohab-Refaai/Diabetes_Data_Mining
""")

code(r"""
# ---- setup: paths, imports, seeds ------------------------------------------------
# sys: edit the import path; json: save results; warnings: available to silence noisy warnings
import sys, json, warnings
# Path: operating-system-independent file paths
from pathlib import Path
# project root = parent folder when the notebook runs from notebooks/, otherwise the current folder
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
# make the project's src/ package importable
sys.path.insert(0, str(ROOT))

# numpy for arrays/maths, pandas for tables
import numpy as np, pandas as pd
# matplotlib for all plots
import matplotlib.pyplot as plt
# draw figures inside the notebook
%matplotlib inline
# display() shows DataFrames as tables, Markdown() renders formatted text
from IPython.display import display, Markdown

# project settings: feature names, file paths, random seed, colours
from src import config as C
# P = cleaning/preprocessing, V = plotting, O = outlier detection
from src import preprocessing as P, visualization as V, outlier_detection as O
# M = classification models, E = evaluation metrics, K = clustering
from src import classification as M, evaluation as E, clustering as K

# create outputs/figures, outputs/tables, outputs/models and data/processed if missing
C.ensure_dirs()
# fix numpy's random seed (42) so results are reproducible
np.random.seed(C.RANDOM_STATE)
# show wide tables without wrapping and up to 30 columns
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
# dictionary that collects key numbers -> saved later to outputs/tables/results_summary.json
RESULTS = {}
# helper: save a table as CSV in outputs/tables and return it unchanged (so it can be displayed)
def save_table(df, name, index=True):
    # write the CSV, then hand back the same DataFrame
    df.to_csv(C.TABLES / f"{name}.csv", index=index); return df
# confirm where the project lives
print("Project root:", ROOT)
""", "Imports the libraries and the project's own `src` modules, fixes the random seed (42) for reproducibility, creates the output folders and defines a small `save_table` helper that writes every result table to `outputs/tables/`.")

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
# print each data source (name -> URL) stored in the config
for k, v in C.DATASET_SOURCES.items():
    # left-align the name in 35 characters, then the URL
    print(f"{k:35s} {v}")
# load the main CSV (with column headers) and validate its 9-column schema
raw = P.load_raw(C.RAW_CSV)
# load the independent header-less mirror of the same dataset
mirror = P.load_raw(C.DATA_RAW / "pima-indians-diabetes.data.csv")
# both files must have 768 rows x 9 columns
print("\nShape (headed CSV):", raw.shape, "| shape (mirror):", mirror.shape)
# check that every single value is identical in the two downloads
print("Mirrors identical:", np.allclose(raw.values, mirror.values))
# remember the dataset size and the cross-check result
RESULTS["dataset"] = {"rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
                      "mirrors_identical": bool(np.allclose(raw.values, mirror.values))}
""", "Loads the Pima dataset from `data/raw/`, checks its shape, and verifies it is identical to a second, independent download (proof that the data are real and unmodified).")

md("## 1.4 Initial inspection: `head()`, `shape`, `info()`, `describe()`, `value_counts()`")
code(r"""
# show the first 10 patients
display(raw.head(10))
# number of rows and columns
print('shape =', raw.shape)
""", "Shows the first ten records and the table shape (768 rows × 9 columns).")
code(r"""
# column names, data types and non-null counts
raw.info()
""", "Lists every column with its data type and count of non-null values.")
code(r"""
# summary statistics per column (count, mean, std, min, quartiles, max), transposed so features are rows
display(raw.describe().T.round(2))
""", "Prints descriptive statistics for every column; the minimum of 0 for Glucose, BloodPressure, SkinThickness, Insulin and BMI already reveals hidden missing values.")
code(r"""
# count patients per class and rename 0/1 to readable names
vc = raw[C.TARGET].value_counts().rename(index=C.CLASS_NAMES)
# show counts and percentages side by side
display(pd.DataFrame({"count": vc, "percent": (100 * vc / vc.sum()).round(2)}))
# store the class counts
RESULTS["class_counts"] = {k: int(v) for k, v in vc.items()}
""", "Counts diabetic vs non-diabetic patients (class balance of the target `Outcome`).")

md("## 1.5 Feature dictionary")
code(r"""
# build a table: description, data type and role of every column
fd = pd.DataFrame({"description": C.FEATURE_DESCRIPTIONS,
                   "dtype": raw.dtypes.astype(str),
                   "role": pd.Series(["input feature"] * 8 + ["target (never a model input)"], index=C.FEATURES + [C.TARGET])})
# show the dictionary
display(fd)
""", "Builds the feature dictionary: what each column means, its data type, and whether it is an input or the target.")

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
| Association rules (Apriori) | — | **Not used:** all variables are continuous measurements, not transactions/baskets; discretising them only to run Apriori would add arbitrary bins. The brief requires *one or more* of the four topics; three are covered. |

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
# strip whitespace from column names/text and lower-case text categories
clean0 = P.clean_inconsistent(raw)
# confirm the column names are clean
print("Column names after strip:", list(clean0.columns))
# list text columns (none here -> nothing to unify, e.g. "Male"/"male")
print("Object (text) columns:", list(clean0.select_dtypes("object").columns) or "none -> no categorical normalisation needed")
# confirm every column is numeric
print("All numeric:", all(pd.api.types.is_numeric_dtype(t) for t in clean0.dtypes))
""", "Handles blank spaces and inconsistent entries: strips whitespace and unifies text categories, then confirms there are no text columns to fix.")

md("## 2.2 Missing values (5.1)\n### Explicit missing values (`isnull()`)")
code(r"""
# count and percentage of NaN per column (isnull().sum())
miss_explicit = P.missing_summary(raw)
# show it as one row per statistic
display(miss_explicit.T)
# total number of empty cells in the raw file
print("Explicit NaN cells:", int(raw.isnull().sum().sum()))
""", "Inspects explicit missing values per column with `isnull().sum()` and the percentage per column.")
md(r"""
`isnull()` reports **zero** missing values — but that is misleading. Zeros encode "not measured" in five columns.

### Hidden missing values: zeros
**Decision rule:** a zero is treated as missing only where zero is physiologically impossible
(Glucose, BloodPressure, SkinThickness, Insulin, BMI). **Pregnancies = 0 is valid** (never pregnant) and is kept. Age and DPF have no zeros.
""")
code(r"""
# count zeros per column and record the decision (missing vs valid) for each
zt = save_table(P.zero_summary(raw), "zero_value_audit", index=False)
# show the zero audit
display(zt)
""", "Audits zero values column by column and records which zeros are impossible (→ missing) and which are valid (Pregnancies = 0).")
code(r"""
# full cleaning: strip text, drop irrelevant columns, drop duplicates, impossible zeros -> NaN, plausibility check
df, log = P.clean_dataset(raw)
# missing counts/percentages after the zero fix (saved as a table)
miss_after = save_table(log.missing_after_zero_fix, "missing_after_zero_to_nan")
# show them
display(miss_after.T)
# bar chart of % missing per feature
V.missing_bar(miss_after.drop(index=C.TARGET), "Missing values after converting impossible zeros to NaN", save="02_missing_bar")
# render the bar chart
plt.show()
# matrix plot: which rows are missing which features
V.missing_matrix(df, save="02_missing_matrix"); plt.show()
# store % missing per feature
RESULTS["missing_pct"] = miss_after["missing_pct"].drop(C.TARGET).to_dict()
""", "Runs the cleaning pipeline (impossible zeros become NaN) and plots how much is missing per feature and in which rows.")
md(r"""
**Interpretation.** Insulin (~49 %) and SkinThickness (~30 %) are heavily missing; BloodPressure (~4.6 %), BMI (~1.4 %) and Glucose (~0.7 %) lightly.
The missingness map shows Insulin and SkinThickness are frequently missing **together** (same rows), typical of a test that was simply not performed.
Dropping incomplete rows would discard about half of the data, so we **impute**.

### Imputation strategy (mean vs median, chosen statistically)
Rule: **median** when |skewness| ≥ 0.5 (robust to the long right tails of Insulin, SkinThickness, BMI, Age, DPF); **mean** only when the distribution is roughly symmetric.
For classification the rule and the imputer are fitted on the training split only (inside the pipeline).
""")
code(r"""
# skewness of each feature and the imputation strategy it implies (median if |skew| >= 0.5, else mean)
skew_tab = pd.DataFrame({"skewness": df[C.FEATURES].skew().round(3),
                         "strategy": pd.Series(P.choose_imputation_strategy(df))})
# save and show the table
display(save_table(skew_tab, "imputation_strategy"))
""", "Chooses mean or median imputation for each feature from its skewness (median for skewed features, as the brief requires).")
md(r"""
Only **BloodPressure** is close to symmetric (|skew| < 0.5) → mean; every other feature is right-skewed → median.
Indicator columns for missingness were considered but not added, to keep the 8-feature input schema required by the GUI.
""")

md("## 2.3 Remove irrelevant features (5.2)")
code(r"""
# look for ID-like columns (all values unique) and constant columns (one value)
found = P.find_irrelevant_columns(raw)
# report ID-like columns
print("ID-like columns:", found["id_like"] or "none")
# report constant columns
print("Constant columns:", found["constant"] or "none")
# report what the cleaning step actually dropped
print("Columns dropped:", log.dropped_columns or "none")
# number of distinct values per column (evidence for the decision)
print("Unique values per column:"); display(raw.nunique().to_frame("n_unique").T)
""", "Looks for ID-like or constant columns that add no information (none exist, so nothing is dropped).")
md("""No ID-like or constant column exists, and all eight features are medically meaningful, so **nothing is removed**.
`Outcome` is kept as the target but is never an input to classifiers or clustering.""")

md("## 2.4 Duplicates (5.3)")
code(r"""
# count fully identical rows with duplicated()
n_dup = int(raw.duplicated().sum())
# report it
print("Duplicate rows found:", n_dup)
# records before and after dropping duplicates
print("Records before:", log.n_raw, "| after duplicate removal:", log.n_after_duplicates)
# store the count
RESULTS["duplicates"] = n_dup
""", "Detects and removes duplicate records with `duplicated()`.")
md("No exact duplicates exist, so all 768 records are retained.")

md(r"""
## 2.5 Outlier investigation and treatment (5.4)
We separate **impossible values** (data errors → corrected) from **valid but unusual values** (real patients → retained).
""")
code(r"""
# box plots of the raw data (zeros still present)
V.boxplots(raw, "Raw data boxplots (zeros still present)", save="02_boxplots_raw"); plt.show()
# count values outside broad physiological limits per feature
plaus = save_table(log.plausibility, "plausibility_check", index=False)
# show the plausibility check
display(plaus)
""", "Draws box plots of the raw features and checks every value against broad physiological limits to separate data errors from real extremes.")
md(r"""
**Interpretation.**
* In the raw boxplots, the "outliers" at **0** for Glucose, BloodPressure, SkinThickness, Insulin and BMI are the **impossible zeros** → already converted to NaN and imputed (corrected, not deleted).
* After that, every value lies inside broad physiological plausibility limits (`n_implausible = 0` everywhere): e.g. BloodPressure 24 mm Hg, Insulin 846 µU/mL, SkinThickness 99 mm and 17 pregnancies are extreme but **possible**.
* Therefore **no records are removed**. Valid extremes carry real clinical information (very high glucose is exactly what we want the model to learn from).
  They are flagged and studied with three statistical detectors in Part 4-A rather than deleted.
""")
code(r"""
# impute missing values on the full table (used only for plots, outlier views and clustering)
imp = P.impute_full(df)
# box plots before vs after cleaning
V.boxplots_before_after(raw, imp, save="02_boxplots_before_after"); plt.show()
# how many values per feature lie beyond the IQR fences after cleaning
iqr_counts = O.iqr_method(df[C.FEATURES]).per_feature_counts()
# print them (they are kept, not removed)
print("IQR-flagged values per feature after cleaning (retained, not removed):"); print(iqr_counts.to_string())
""", "Imputes the missing values for exploration and compares box plots before and after cleaning; valid extreme values are counted but kept.")
md(r"""
**Interpretation.** After cleaning, the zero spikes disappear and the lower whiskers move to realistic values. Imputation compresses the
Insulin and SkinThickness boxes toward their medians (many identical imputed values) — a known side-effect that slightly understates their variance.
Remaining points beyond the whiskers are real high readings and are kept.

## 2.6 Encoding (5.8)
All eight inputs are already numeric measurements on meaningful scales; the target is already 0/1. There are **no categorical variables**, so
Label/One-Hot encoding is unnecessary. Encoding numeric features would add no information and could destroy their ordering.
""")
code(r"""
# list non-numeric columns (none -> no encoding needed)
print("Categorical columns:", list(df.select_dtypes(exclude="number").columns) or "none")
# the target is already coded 0/1
print("Target values:", sorted(df[C.TARGET].unique()))
""", "Confirms that no categorical columns exist (so Label/One-Hot encoding is not needed) and that the target is already 0/1.")

md("## 2.7 Logical arrangement (5.7): samples in rows, features in columns, clean index")
code(r"""
# columns must be the 8 features followed by the target
assert list(df.columns) == C.FEATURES + [C.TARGET]
# index must be 0..n-1 and unique
assert df.index.equals(pd.RangeIndex(len(df))) and df.index.is_unique
# one row per patient, 9 columns
print("Rows = patients:", len(df), "| Columns = 8 features + target:", df.shape[1])
# describe the index
print("Index: RangeIndex 0..", len(df) - 1, "unique =", df.index.is_unique)
""", "Checks the logical arrangement: one patient per row, one feature per column, and a clean unique index.")

md(r"""
## 2.8 Scaling (5.5)
Three versions are created and saved: **unscaled cleaned**, **StandardScaler** (mean 0, SD 1) and **MinMaxScaler** ([0, 1]).
These full-table versions are for exploration and clustering (unsupervised, no label → no target leakage).
For classifiers, scaling is refitted on the training folds inside each pipeline.
""")
code(r"""
# build three versions: unscaled, StandardScaler and MinMaxScaler
versions = P.scaled_versions(imp)
# save the cleaned table that still has NaN
df.to_csv(C.DATA_PROCESSED / "diabetes_cleaned_with_nan.csv", index=False)
# save the cleaned and imputed table
imp.to_csv(C.DATA_PROCESSED / "diabetes_cleaned_imputed.csv", index=False)
# save each scaled version with the target column attached
for name, v in versions.items():
    # one CSV per version in data/processed/
    v.assign(Outcome=imp[C.TARGET].values).to_csv(C.DATA_PROCESSED / f"diabetes_{name}.csv", index=False)
# compare mean/std/min/max of the three versions
display(pd.concat({k: v.describe().loc[["mean", "std", "min", "max"]].round(2) for k, v in versions.items()}))
# where the files went
print("Saved to", C.DATA_PROCESSED)
""", "Creates and saves the unscaled, standardised (StandardScaler) and min-max (MinMaxScaler) versions of the dataset, used later to compare the effect of scaling.")
md("Unscaled features span very different ranges (DPF ≈ 0–2.4 vs Insulin ≈ 14–846). Distance-based methods (KNN, SVM, K-Means) would be dominated by Insulin without scaling; the measured effect is in Part 5.")

md(r"""
## 2.9 Train/test split (leakage control)
Stratified 80/20 split, `random_state=42`. The split is made on the **cleaned-but-not-imputed** table; imputation and scaling are learned from the training rows only.
""")
code(r"""
# stratified 80/20 split (test_size=0.2, random_state=42); X has no Outcome column
X_train, X_test, y_train, y_test = P.split_xy(df)
# training size and diabetic share
print("Train:", X_train.shape, "diabetic share %.3f" % y_train.mean())
# test size and diabetic share (same ~35 % thanks to stratification)
print("Test: ", X_test.shape, "diabetic share %.3f" % y_test.mean())
# no patient may appear in both sets
assert set(X_train.index).isdisjoint(X_test.index)
# the target must never be an input feature
assert C.TARGET not in X_train.columns
# store split sizes and class rates
RESULTS["split"] = {"train": int(len(X_train)), "test": int(len(X_test)),
                    "train_pos_rate": float(y_train.mean()), "test_pos_rate": float(y_test.mean())}
""", "Splits the data into a stratified training set (80 %) and test set (20 %) and proves there is no overlap and no target leakage.")

# ===================================================================== PART 3
md(r"""
# Part 3 — Data Visualisation
All figures are saved in `outputs/figures/`. Non-diabetic = **blue (circle)**, Diabetic = **orange (triangle)**.

### 3.1 Line plot — not applicable
The dataset has **no timestamp or time-series feature**; row order is not time. Drawing a line through patients in row order would invent a trend.
So no line plot of the data is produced; the placeholder figure below documents this decision. (Line charts are used later where the x-axis is genuinely ordered — the elbow curve over K.)
""")
code(r"""
# draw a placeholder figure that explains why a time line plot does not apply
V.line_plot_not_applicable(save='03_line_plot_not_applicable'); plt.show()
""", "Documents why a time-based line plot is not applicable (the data have no time column).")

md("### 3.2 Bar chart and 3.5 Pie chart — class distribution")
code(r"""
# bar chart of patients per class
V.class_bar(df[C.TARGET], save='03_class_bar'); plt.show()
# pie chart of the class shares
V.class_pie(df[C.TARGET], save='03_class_pie'); plt.show()
""", "Draws the bar chart and pie chart of the class distribution (diabetic vs non-diabetic).")
md("**Interpretation.** 500 non-diabetic (65.1 %) vs 268 diabetic (34.9 %). The imbalance means a model that always predicts 'non-diabetic' already scores 65 % accuracy — the baseline every model must beat, and the reason we stratify, use class weights and report Recall/F1/AUC.")

md("### 3.3 Histograms of all features (after cleaning, before imputation), by Outcome")
code(r"""
# one histogram per feature, diabetic and non-diabetic overlaid
V.histograms(df, hue=df[C.TARGET], save='03_histograms_by_outcome'); plt.show()
""", "Draws a histogram for every numeric feature, split by class.")
md("**Interpretation.** Glucose shows the clearest class separation: diabetic patients are shifted to higher values. BMI and Age are also shifted upward for diabetics. Insulin, DPF, Age and Pregnancies are strongly right-skewed (skew > 1), which justified median imputation. BloodPressure is the most symmetric feature.")

md("### 3.4 Q-Q plots")
code(r"""
# Q-Q plots of key features against the normal distribution
V.qq_plots(df, save='03_qq_plots'); plt.show()
""", "Draws Q-Q plots to check how close key features are to a normal distribution.")
md("**Interpretation.** Glucose follows the normal reference line closely in the middle with a slightly light lower tail. Insulin bends sharply upward (heavy right tail, far from normal) and BMI shows a mild right tail. This confirms that normal-theory rules (SD/Z-score) will behave differently on Insulin than on Glucose, motivating the robust IQR comparison in Part 4-A.")

md("### 3.6 Boxplots before and after cleaning — shown in Part 2.5 (`02_boxplots_raw.png`, `02_boxplots_before_after.png`).")

md("### 3.7 Scatter plot: Glucose vs BMI coloured by Outcome")
code(r"""
# scatter of Glucose vs BMI, coloured and shaped by class
V.scatter_glucose_bmi(imp, imp[C.TARGET], save='03_scatter_glucose_bmi'); plt.show()
""", "Draws a 2-D scatter plot of Glucose vs BMI coloured by diabetic / non-diabetic.")
md("**Interpretation.** Diabetic patients concentrate in the upper-right (Glucose > ~125 mg/dL and BMI > ~30). The classes overlap heavily in the middle, so no single line separates them perfectly — an early hint that accuracy will be well below 100 %.")

md("### 3.8 Bubble plot: Glucose vs BMI, bubble size = Age")
code(r"""
# same scatter, with bubble size proportional to Age
V.bubble_plot(imp, imp[C.TARGET], 'Age', save='03_bubble_glucose_bmi_age'); plt.show()
""", "Draws a bubble plot where bubble size represents a third variable (Age).")
md("**Interpretation.** Large bubbles (older patients) are more frequent among the diabetic triangles at high glucose, showing that Age adds information beyond Glucose and BMI.")

md("### 3.10 Correlation heatmap")
code(r"""
# heatmap of the correlation matrix
V.correlation_heatmap(imp, save='03_correlation_heatmap'); plt.show()
# correlation of each feature with Outcome, strongest first
corr_t = imp.corr()[C.TARGET].drop(C.TARGET).sort_values(ascending=False)
# save and show it
display(save_table(corr_t.round(3).to_frame("r_with_Outcome"), "correlation_with_outcome"))
# store it
RESULTS["corr_with_outcome"] = corr_t.round(3).to_dict()
""", "Draws the correlation heatmap and ranks the features by their correlation with diabetes.")
md("**Interpretation.** Glucose has the strongest linear association with Outcome, followed by BMI, Age and Pregnancies. Age–Pregnancies and BMI–SkinThickness are the strongest feature pairs (moderate, r ≈ 0.54 and ≈ 0.54), so multicollinearity is mild and no feature needs to be dropped. Correlation captures only linear association.")

md("### 3.11 Pairplot of key features")
code(r"""
# pairwise scatter plots of the key features, coloured by class
V.pairplot(imp, imp[C.TARGET], save='03_pairplot'); plt.show()
""", "Draws a pairplot of the key features to see how pairs of features separate the classes.")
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
# inputs = the 8 cleaned features, NaN kept (missing values are never flagged)
X_out = df[C.FEATURES]
# run SD, IQR and Z-score with default thresholds
out_table, out_res = O.compare_methods(X_out)
# save and show the comparison table (records/cells flagged per method)
display(save_table(out_table, "outlier_method_comparison", index=False))
# heading for the next table
display(Markdown("**Agreement between methods (Jaccard index of flagged records)**"))
# overlap between the sets of flagged records
display(save_table(out_res["_agreement"], "outlier_method_agreement"))
# store the main numbers
RESULTS["outliers"] = out_table[["method", "threshold", "flagged_records", "flagged_pct"]].to_dict("records")
""", "Runs the three outlier detectors (Standard Deviation, IQR, Z-score) and compares how many records each flags and how much they agree.")
code(r"""
# one score histogram per method
for name in ["Standard Deviation", "IQR", "Z-Score"]:
    # results of this method
    r = out_res[name]
    # an extra reference threshold drawn on each histogram
    extra = {"Standard Deviation": {"k = 3": 3.0}, "Z-Score": {"t = 2": 2.0}, "IQR": {"k = 3 (extreme)": 3.0}}[name]
    # histogram of outlier scores with the threshold as a vertical line
    V.outlier_score_hist(r, save=f"04A_outlier_score_{name.replace(' ', '_').lower()}", extra_lines=extra); plt.show()
""", "Draws the score plot required by the brief: a histogram of each method's outlier score with the threshold drawn as a vertical line.")
code(r"""
# bar chart comparing the % of records flagged by each method
V.outlier_method_comparison(out_table, save="04A_outlier_method_comparison"); plt.show()
# scatter of Glucose vs Insulin with IQR outliers highlighted
V.outlier_scatter(df, out_res["IQR"], "Glucose", "Insulin", save="04A_outlier_scatter_iqr"); plt.show()
""", "Compares the methods in a bar chart and shows a scatter plot with IQR outliers highlighted.")
code(r"""
# heading
display(Markdown("**Top 10 most unusual records (IQR score)**"))
# flagged records sorted by score, top 10
top_iqr = out_res["IQR"].flagged_records(df).head(10)
# show them
display(top_iqr)
# save the full flagged lists of each method
save_table(out_res["IQR"].flagged_records(df), "outliers_flagged_iqr")
# Z-score flagged records
save_table(out_res["Z-Score"].flagged_records(df), "outliers_flagged_zscore")
# Standard Deviation flagged records
save_table(out_res["Standard Deviation"].flagged_records(df), "outliers_flagged_std")
# % flagged when each method's threshold changes
sens = pd.DataFrame([{"method": n, "threshold": t, "flagged_pct": O.run_method(n, X_out, t).pct_flagged}
                     for n, ts in {"Standard Deviation": [1.5, 2, 2.5, 3], "IQR": [1.0, 1.5, 2.0, 3.0],
                                   "Z-Score": [2, 2.5, 3, 3.5]}.items() for t in ts])
# show the sensitivity table (threshold x method)
display(Markdown("**Threshold sensitivity**")); display(save_table(sens.pivot(index="threshold", columns="method", values="flagged_pct"), "outlier_threshold_sensitivity"))
# heading for the exploratory cross-tab
display(Markdown("**Exploratory only — diabetes share among flagged vs non-flagged (IQR)**"))
# diabetic share among flagged vs not flagged records
display(O.outcome_crosstab(out_res["IQR"], df[C.TARGET]))
""", "Lists the most unusual records, saves every method's flagged records, tests how the results change with the threshold, and (for exploration only) compares the diabetic share of flagged vs normal records.")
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
* **Output:** the predicted class (Diabetic / Non-diabetic) and the model probability *p*.
* **Pipeline** per model: `ColumnTransformer(SimpleImputer mean/median)` → `Scaler` (StandardScaler for LR, KNN, SVM; none for trees) → classifier. Everything is fit on training folds only.
* **Imbalance:** `class_weight="balanced"` for LR, Decision Tree, Random Forest and SVM; KNN uses distance-weighted votes (tuned). Stratified splits/folds keep the 35 % prevalence everywhere.
* **Consistent outputs:** for every model the predicted class equals *p* ≥ 0.5. For SVM this is enforced explicitly (`ProbabilitySVC`), because scikit-learn's SVC otherwise predicts from its weighted decision function while its probabilities come from a separate Platt calibration, and the two can disagree.
* **Tuning:** `GridSearchCV`, 5-fold stratified CV on the training set, scoring = ROC-AUC (threshold-independent). The test set is used **once** for final evaluation.
* **Baseline:** majority-class `DummyClassifier` — any useful model must beat it.
""")
code(r"""
# timer for the tuning step
import time
# start time
t0 = time.time()
# GridSearchCV (5-fold stratified, ROC-AUC) for LR, KNN, Decision Tree, Random Forest, SVM
best = M.tune_all(X_train, y_train)
# majority-class baseline for comparison
baseline = M.baseline_model(X_train, y_train)
# how long tuning took
print(f"Tuning finished in {time.time() - t0:.1f}s")
# one row per model: scaling, best hyper-parameters, mean and std of the CV AUC
tune_tab = pd.DataFrame([{"model": n, "scaling": tm.scaling, "best_params": tm.best_params,
                          "cv_auc_mean": round(tm.cv_auc_mean, 4), "cv_auc_std": round(tm.cv_auc_std, 4)}
                         for n, tm in best.items()])
# save and show the tuning results
display(save_table(tune_tab, "classification_cv_tuning", index=False))
""", "Tunes the five classifiers (Logistic Regression, KNN, Decision Tree, Random Forest, SVM) with 5-fold cross-validation on the training data only, and builds the majority-class baseline.")
code(r"""
# the fitted pipeline of every tuned model
models = {n: tm.pipeline for n, tm in best.items()}
# evaluate each model once on the held-out test set
evals = {n: E.evaluate_model(m, X_test, y_test) for n, m in models.items()}
# add the baseline in front
evals_with_base = {"Baseline (majority)": E.evaluate_model(baseline, X_test, y_test), **evals}
# attach each model's CV AUC to its row
cv_extra = {n: {"CV_AUC": round(tm.cv_auc_mean, 4)} for n, tm in best.items()}
# one comparison table: one row per model
cmp = E.comparison_table(evals_with_base, cv_extra)
# metric columns to show, in this order (TP/FP/TN/FN = confusion-matrix counts)
cols = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "PR_AUC", "CV_AUC", "TP", "FP", "TN", "FN"]
# keep those columns
cmp = cmp[cols]
# save and show the metrics table
display(save_table(cmp.round(4), "classification_comparison"))
# store it
RESULTS["classification"] = cmp.round(4).reset_index().to_dict("records")
""", "Evaluates every model on the test set and builds the metrics table: Accuracy, Precision, Recall, F1, Specificity, ROC-AUC, PR-AUC, CV-AUC and the confusion-matrix counts.")
code(r"""
# print and save the classification report of each model
for n, e in evals.items():
    # per-class precision, recall, F1 and support
    print(f"===== {n} =====\n{e['report_text']}")
    # save the same report as a CSV
    pd.DataFrame(e["report"]).T.round(4).to_csv(C.TABLES / f"classification_report_{n.lower().replace(' ', '_')}.csv")
""", "Prints scikit-learn's classification report (precision, recall, F1 per class) for every model.")
code(r"""
# confusion matrix of every model
V.confusion_matrices(evals, save="04B_confusion_matrices"); plt.show()
# ROC and precision-recall points obtained by sweeping the decision threshold
cd = E.curves(evals, y_test)
# all ROC curves on the same axes
V.roc_curves(cd, save="04B_roc_curves"); plt.show()
# all precision-recall curves on the same axes (dashed line = prevalence)
V.pr_curves(cd, prevalence=float(y_test.mean()), save="04B_pr_curves"); plt.show()
# grouped bar chart of Precision / Recall / F1 / AUC per model
V.metric_bars(cmp.drop(index="Baseline (majority)"), save="04B_metric_comparison_bars"); plt.show()
""", "Draws the confusion matrices, the ROC curves and the precision-recall curves of all models on the same axes, and the bar chart of Precision / Recall / F1 / AUC per model.")
md("### Interpretation: feature importance and coefficients")
code(r"""
# feature importance of the two tree models
for n in ["Random Forest", "Decision Tree"]:
    # importance of each feature in this model
    fi = M.feature_importance(models[n])
    # save it as a table
    save_table(fi.round(4).to_frame("importance"), f"feature_importance_{n.lower().replace(' ', '_')}")
    # horizontal bar chart of the importances
    V.feature_importance_plot(fi, f"{n}: feature importance", save=f"04B_feature_importance_{n.lower().replace(' ', '_')}"); plt.show()
# Logistic Regression coefficients and odds ratios
coefs = M.logistic_coefficients(models["Logistic Regression"])
# save and show them
display(save_table(coefs.round(4), "logistic_regression_coefficients"))
# bar chart of the coefficients
V.coefficient_plot(coefs, save="04B_logreg_coefficients"); plt.show()
""", "Explains the models: which features matter most for the tree models, and the Logistic Regression coefficients (odds ratios).")
md(r"""
### Decision-threshold trade-off and illustrative risk bands
The default decision threshold is 0.5. Lowering it catches more diabetics (higher Recall, fewer false negatives) at the cost of more false alarms.
Risk bands map the model probability *p* to **Low (p < 0.30)**, **Moderate (0.30 ≤ p < 0.60)**, **High (p ≥ 0.60)**. These cut-offs are illustrative model-score bands chosen for readability — **not** validated clinical categories.
""")
code(r"""
# the 'selected' model = highest cross-validated AUC on the training folds (chosen without looking at the test set)
selected = max(best, key=lambda n: best[n].cv_auc_mean)
# report the choice
print("Selected model (highest CV AUC on training folds):", selected)
# Precision / Recall / FN / FP at several decision thresholds
thr = E.threshold_table(y_test, evals[selected]["y_proba"])
# save and show the threshold table
display(save_table(thr.round(4), "threshold_tradeoff_selected_model", index=False))
# class, probability and risk band for every test patient, plus the true outcome
pred_test = M.predict_with_bands(models[selected], X_test).assign(actual=y_test.values)
# count patients per risk band and true class
band = pd.crosstab(pred_test["risk_band"], pred_test["actual"].map(C.CLASS_NAMES)).reindex(["Low", "Moderate", "High"])
# share of diabetic patients in each band
band["diabetic_share_%"] = (100 * band["Diabetic"] / band.sum(axis=1)).round(1)
# show the risk-band table
display(Markdown("**Risk band vs actual outcome on the test set (selected model)**")); display(save_table(band, "risk_band_vs_actual"))
# save all test predictions
save_table(pred_test, "test_predictions_selected_model")
# store the selected model's name
RESULTS["selected_model"] = selected
# store the threshold table
RESULTS["threshold_tradeoff"] = thr.round(4).to_dict("records")
# store the risk-band table
RESULTS["risk_band_table"] = band.reset_index().to_dict("records")
""", "Picks the selected model (best cross-validated AUC), shows how Precision and Recall change when the decision threshold moves, and checks the illustrative Low / Moderate / High risk bands against the true outcomes.")
code(r"""
# save every fitted pipeline (imputer + scaler + model) to outputs/models/ for the GUI
paths = {n: M.save_model(m, n) for n, m in models.items()}
# manifest: selected model, file names, features, risk bands and tuned parameters
json.dump({"selected": selected, "models": {n: Path(p).name for n, p in paths.items()},
           "features": C.FEATURES, "risk_bands": C.RISK_BANDS,
           "best_params": {n: {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in tm.best_params.items()} for n, tm in best.items()}},
          open(C.MODELS / "model_manifest.json", "w"), indent=2)
# load the selected model back from disk
reloaded = M.load_model(selected)
# the reloaded model must give exactly the same probabilities
assert np.allclose(reloaded.predict_proba(X_test)[:, 1], evals[selected]["y_proba"])
# confirm
print("Saved models:", list(paths.values())); print("Reload check passed.")
""", "Saves all trained models (with their preprocessing) to disk, writes a manifest for the GUI, and checks that a reloaded model gives identical predictions.")
code(r"""
# confusion-matrix counts of the selected model
e = evals[selected]; m = e["metrics"]; tp, fp, tn, fn = m["TP"], m["FP"], m["TN"], m["FN"]
# Accuracy, Precision and Recall computed by hand from the counts
manual = {"Accuracy": (tp + tn) / (tp + tn + fp + fn), "Precision": tp / (tp + fp), "Recall": tp / (tp + fn)}
# F1 = harmonic mean of Precision and Recall
manual["F1"] = 2 * manual["Precision"] * manual["Recall"] / (manual["Precision"] + manual["Recall"])
# compare each hand-computed metric with scikit-learn's value
for k, v in manual.items():
    # they must match to 12 decimal places
    assert abs(v - m[k]) < 1e-12, k
    # print both values
    print(f"{k:9s} sklearn={m[k]:.4f} manual={v:.4f}  OK")
# AUC by the rank (Mann-Whitney) definition: probabilities of the diabetic and the non-diabetic patients
p = e["y_proba"]; pos, neg = p[y_test.values == 1], p[y_test.values == 0]
# share of (diabetic, non-diabetic) pairs ranked correctly, ties counted as one half
auc_manual = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
# must equal scikit-learn's ROC-AUC
assert abs(auc_manual - m["ROC_AUC"]) < 1e-12
# print both values
print(f"ROC_AUC   sklearn={m['ROC_AUC']:.4f} manual={auc_manual:.4f}  OK")
""", "Verifies the metrics by hand: recomputes Accuracy, Precision, Recall, F1 and ROC-AUC from the confusion matrix and the probabilities, and checks they equal scikit-learn's numbers.")

# ===================================================================== PART 4C
md(r"""
## C. Clustering (patient segmentation)
* Inputs: the 8 **imputed** features only — `Outcome` is **excluded** (asserted below).
* **Output:** a cluster label for every patient, plus SSE and silhouette.
* Main analysis on **StandardScaler** features; unscaled runs are compared in Part 5.
* K-Means (k-means++, 20 initialisations, `random_state=42`) and Agglomerative clustering (Ward linkage).
* K is scanned from 2 to 10 with SSE (elbow) and silhouette.
""")
code(r"""
# standardised matrix of the 8 features (no Outcome)
X_clu = K.prepare_matrix(imp, "standard")
# prove the target is not a clustering input
assert X_clu.shape[1] == len(C.FEATURES) and C.TARGET not in C.FEATURES
# K-Means for K = 2..10: SSE and silhouette
km_scan = save_table(K.kmeans_scan(X_clu).round(4), "kmeans_k_scan", index=False)
# hierarchical (Ward) for K = 2..10: SSE and silhouette
ag_scan = save_table(K.agglomerative_scan(X_clu).round(4), "agglomerative_k_scan", index=False)
# choose K: the largest K whose silhouette is within 0.01 of the best
K_CHOSEN = K.choose_k(km_scan)
# report it
print("Chosen K:", K_CHOSEN)
# show both scans side by side
display(pd.concat({"K-Means": km_scan.set_index("k"), "Hierarchical (Ward)": ag_scan.set_index("k")}, axis=1))
# elbow (SSE) and silhouette curves for K-Means
V.elbow_silhouette(km_scan, K_CHOSEN, "K-Means", save="04C_kmeans_elbow_silhouette"); plt.show()
# the same curves for hierarchical clustering
V.elbow_silhouette(ag_scan, K_CHOSEN, "Hierarchical (Ward)", save="04C_hierarchical_sse_silhouette"); plt.show()
# store the chosen K
RESULTS["k_chosen"] = K_CHOSEN
""", "Scans K = 2…10 for K-Means and hierarchical clustering, computes the SSE (elbow method) and silhouette, and chooses the number of clusters.")
md(r"""
**Choosing K.** The elbow curve has no sharp bend (SSE decreases smoothly), and the silhouette is highest at K = 2 with K = 3 practically tied (difference ≈ 0.001).
Rule used (`clustering.choose_k`): among K whose silhouette is within 0.01 of the best, take the largest → **K = 3**, which gives more informative segments at no real loss of separation.
For Ward clustering alone the silhouette peaks at K = 4 (≈ 0.14), but stays below every K-Means value; K = 3 is used for both methods so that they can be compared like-for-like.
Silhouette values around 0.2 indicate **weak, overlapping cluster structure** — patients form a continuum rather than well-separated groups. This is stated as a limitation.
""")
code(r"""
# K-Means labels with the chosen K
lab_km, km_model = K.run_kmeans(X_clu, K_CHOSEN)
# hierarchical (Ward) labels with the same K
lab_ag, _ = K.run_agglomerative(X_clu, K_CHOSEN)
# renumber clusters by ascending mean Glucose so the labels are comparable
lab_km = K.relabel_by_glucose(imp, lab_km); lab_ag = K.relabel_by_glucose(imp, lab_ag)
# project the 8-D data onto 2 principal components for plotting
coords, var = K.pca_2d(X_clu)
# PCA scatter coloured by cluster, both methods side by side
V.pca_side_by_side(coords, {f"K-Means (K={K_CHOSEN})": lab_km, f"Hierarchical Ward (K={K_CHOSEN})": lab_ag}, var,
                   save="04C_pca_clusters"); plt.show()  # save the figure, then display it
# number of patients per cluster for each method
V.cluster_sizes({"K-Means": lab_km, "Hierarchical": lab_ag}, save="04C_cluster_sizes"); plt.show()
# Ward linkage matrix for the dendrogram
Z = K.linkage_matrix(X_clu, "ward")
# dendrogram with the cut that gives K clusters
V.dendrogram_plot(Z, K_CHOSEN, save="04C_dendrogram"); plt.show()
""", "Runs K-Means and hierarchical clustering with the chosen K and shows the clusters on a PCA plot, the cluster sizes and the dendrogram.")
code(r"""
# overall mean and SD of each feature (reference for the profiles)
overall_mean, overall_std = imp[C.FEATURES].mean(), imp[C.FEATURES].std()
# mean of every feature per K-Means cluster
prof_km = save_table(K.cluster_profiles(imp, lab_km), "cluster_profiles_kmeans")
# mean of every feature per hierarchical cluster
prof_ag = save_table(K.cluster_profiles(imp, lab_ag), "cluster_profiles_hierarchical")
# show the K-Means profiles
display(Markdown("**K-Means cluster profiles (means, original units)**")); display(prof_km)
# show the hierarchical profiles
display(Markdown("**Hierarchical cluster profiles (means, original units)**")); display(prof_ag)
# heatmap: how far each cluster mean is from the overall mean (in SDs)
V.cluster_profile_heatmap(prof_km, overall_mean, overall_std, "K-Means cluster profiles", save="04C_profiles_kmeans"); plt.show()
# the same heatmap for hierarchical clusters
V.cluster_profile_heatmap(prof_ag, overall_mean, overall_std, "Hierarchical cluster profiles", save="04C_profiles_hierarchical"); plt.show()
# a one-line description of each K-Means cluster (its most distinctive features)
for k, txt in K.describe_clusters(prof_km, overall_mean, overall_std).items():
    # print the description
    print(f"K-Means cluster {k}: {txt}")
""", "Builds the cluster profiles (average patient in each cluster), draws them as heatmaps and describes each cluster in words.")
code(r"""
# Exploratory only: Outcome is compared AFTER clustering; it was never an input.
# diabetic count and share per K-Means cluster
ok_km = save_table(K.outcome_by_cluster(lab_km, imp[C.TARGET]), "cluster_vs_outcome_kmeans")
# diabetic count and share per hierarchical cluster
ok_ag = save_table(K.outcome_by_cluster(lab_ag, imp[C.TARGET]), "cluster_vs_outcome_hierarchical")
# show the K-Means table
display(Markdown("**K-Means clusters vs Outcome**")); display(ok_km)
# show the hierarchical table
display(Markdown("**Hierarchical clusters vs Outcome**")); display(ok_ag)
# bar chart of the diabetic share per K-Means cluster
V.cluster_outcome_bar(ok_km, "Diabetic share per K-Means cluster (post-hoc)", save="04C_cluster_outcome_kmeans"); plt.show()
# save every patient's cluster labels together with the features
pd.DataFrame({"kmeans_cluster": lab_km, "hierarchical_cluster": lab_ag}).assign(**imp).to_csv(C.TABLES / "cluster_assignments.csv", index=False)
# store the K-Means profiles
RESULTS["clusters_kmeans"] = prof_km.reset_index().to_dict("records")
# store the cluster-vs-outcome table
RESULTS["cluster_outcome_kmeans"] = ok_km.reset_index().to_dict("records")
""", "After clustering (never before), compares each cluster with the real diabetes outcome, for interpretation only, and saves every patient's cluster label.")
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
# metrics table with the best value of each column highlighted
display(cmp.round(3).style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "CV_AUC"], color="#cce3fd"))
# real models only (baseline removed)
real = cmp.drop(index="Baseline (majority)")
# best model and value for each metric
summary = {
    "best_test_auc": (real["ROC_AUC"].idxmax(), round(real["ROC_AUC"].max(), 4)),
    "best_test_recall": (real["Recall"].idxmax(), round(real["Recall"].max(), 4)),
    "best_test_f1": (real["F1"].idxmax(), round(real["F1"].max(), 4)),
    "best_test_precision": (real["Precision"].idxmax(), round(real["Precision"].max(), 4)),
    "best_test_accuracy": (real["Accuracy"].idxmax(), round(real["Accuracy"].max(), 4)),
    "best_cv_auc": (real["CV_AUC"].idxmax(), round(real["CV_AUC"].max(), 4)),
    "auc_range": (round(real["ROC_AUC"].min(), 4), round(real["ROC_AUC"].max(), 4)),
}
# print the winners
for k, v in summary.items(): print(f"{k:22s} {v}")
# store them
RESULTS["classification_summary"] = summary
""", "Shows the final classifier comparison table with the best value in each column highlighted, and names the best model for each metric.")
md("## 5.2 Effect of scaling on classification (5-fold CV on training data, tuned parameters)")
code(r"""
# CV AUC and Recall of every model with no scaling, StandardScaler and MinMaxScaler
scal = save_table(M.scaling_comparison(X_train, y_train, best), "scaling_effect_classification", index=False)
# show it as a model x scaler table
display(scal.pivot(index="model", columns="scaling", values=["cv_auc", "cv_recall"]).round(3))
# bar chart: effect of scaling on AUC
V.scaling_effect_plot(scal, "cv_auc", save="05_scaling_effect_auc"); plt.show()
# bar chart: effect of scaling on Recall
V.scaling_effect_plot(scal, "cv_recall", save="05_scaling_effect_recall"); plt.show()
# store it
RESULTS["scaling_classification"] = scal.to_dict("records")
""", "Measures how scaling (none vs StandardScaler vs MinMaxScaler) changes each classifier's cross-validated AUC and Recall.")
md(r"""
**Reading the scaling results.** Tree models split on thresholds, so rescaling does not change them. SVM is the most scale-sensitive: unscaled, the RBF kernel distance is dominated by Insulin.
Note the SVM + MinMax recall collapse: the tuned `gamma` (chosen for standardised features) is far too small for features squeezed into [0, 1], so the kernel values become almost constant (exp(-0.01·d²) ≈ 1) and nearly all Platt probabilities fall below 0.5.
Hyperparameters tuned under one scaler do not transfer automatically to another — scaling and tuning must be chosen together.
""")
md("## 5.3 Clustering: K-Means vs Hierarchical, scaled vs unscaled")
code(r"""
# SSE, silhouette and sizes for K-Means vs Ward, scaled vs unscaled
clu_cmp = save_table(K.compare_methods(imp, K_CHOSEN), "clustering_comparison", index=False)
# show it
display(clu_cmp)
# unscaled feature matrix
X_raw = K.prepare_matrix(imp, "none")
# K-Means on unscaled data, renumbered by glucose
lab_km_raw, _ = K.run_kmeans(X_raw, K_CHOSEN); lab_km_raw = K.relabel_by_glucose(imp, lab_km_raw)
# PCA of the unscaled data
coords_raw, var_raw = K.pca_2d(X_raw)
# PCA scatter of the unscaled clusters
V.pca_side_by_side(coords_raw, {f"K-Means UNSCALED (K={K_CHOSEN}) - PCA of raw features": lab_km_raw}, var_raw, save="05_pca_unscaled_kmeans"); plt.show()
# profiles of the unscaled clusters (they turn out to be insulin bands)
display(Markdown("**Unscaled K-Means cluster profiles**")); display(save_table(K.cluster_profiles(imp, lab_km_raw), "cluster_profiles_kmeans_unscaled"))
# agreement between scaled and unscaled labels (Adjusted Rand Index)
print("ARI between scaled and unscaled K-Means labels:", round(E.agreement(lab_km, lab_km_raw), 4))
# store the comparison
RESULTS["clustering_comparison"] = clu_cmp.to_dict("records")
""", "Compares K-Means with hierarchical clustering, and scaled with unscaled data, using SSE, silhouette, cluster profiles and the Adjusted Rand Index.")
md(r"""
**Why the unscaled silhouette looks "better" but is not.** SSE and silhouette are computed in each run's own feature space, so unscaled and scaled values are **not comparable**.
Without scaling, Insulin (range ≈ 14–846) dominates every distance: the clusters become essentially *insulin bands* (see the unscaled profile table), and the high silhouette simply reflects separation along one variable.
Scaled clustering uses all eight features on an equal footing and yields medically more meaningful segments.
""")
md("## 5.4 Outlier-method comparison — table and figures in Part 4-A (`outlier_method_comparison.csv`, `04A_*.png`).")
code(r"""
# outlier summary: method, threshold, records and cells flagged
display(out_table[["method", "threshold", "flagged_records", "flagged_pct", "flagged_cells"]])
# write all collected numbers to results_summary.json
json.dump(RESULTS, open(C.TABLES / "results_summary.json", "w"), indent=2, default=str)
# confirm
print("Saved results_summary.json")
""", "Repeats the outlier-method summary and saves every key number of the notebook to `outputs/tables/results_summary.json`.")
md("## 5.5 Discussion (numbers are printed by the cells above and in `results_summary.json`)")
code(r"""
# best-model summary and the baseline row
s = RESULTS["classification_summary"]; b = cmp.loc["Baseline (majority)"]
# CV AUC indexed by (model, scaling)
sa = scal.set_index(["model", "scaling"])["cv_auc"]
# discussion sentences filled with the computed numbers (no hand-typed results)
lines = [
 f"* **Overall ranking.** On the held-out test set ROC-AUC ranges {s['auc_range'][0]:.3f}-{s['auc_range'][1]:.3f}; the best test AUC is {s['best_test_auc'][0]} ({s['best_test_auc'][1]:.3f}) and the best CV AUC on training folds is {s['best_cv_auc'][0]} ({s['best_cv_auc'][1]:.3f}). Differences of 0.01-0.02 AUC are within the noise of a 154-patient test set, so no single model is decisively best.",
 f"* **Baseline.** The majority-class baseline reaches accuracy {b['Accuracy']:.3f} but Recall 0 - it misses every diabetic patient. All models beat it on F1 and AUC.",
 f"* **Identifying positives (Recall).** Highest Recall: {s['best_test_recall'][0]} ({s['best_test_recall'][1]:.3f}). Highest Precision: {s['best_test_precision'][0]} ({s['best_test_precision'][1]:.3f}). For screening, a false negative (a missed diabetic) is costlier than a false alarm, so Recall is weighted above Accuracy.",
 f"* **Precision-Recall trade-off.** For {selected}, lowering the threshold from 0.5 to 0.3 changes Recall {thr.set_index('threshold').loc[0.5, 'Recall']:.3f} -> {thr.set_index('threshold').loc[0.3, 'Recall']:.3f} and Precision {thr.set_index('threshold').loc[0.5, 'Precision']:.3f} -> {thr.set_index('threshold').loc[0.3, 'Precision']:.3f} (FN {int(thr.set_index('threshold').loc[0.5, 'FN'])} -> {int(thr.set_index('threshold').loc[0.3, 'FN'])}).",
 f"* **Scaling.** SVM depends most on scaling (CV AUC {sa[('SVM','none')]:.3f} unscaled vs {sa[('SVM','standard')]:.3f} standardised), KNN gains about {sa[('KNN','standard')]-sa[('KNN','none')]:.3f} AUC, Logistic Regression changes only slightly ({sa[('Logistic Regression','none')]:.3f} vs {sa[('Logistic Regression','standard')]:.3f}), and tree models are essentially invariant to monotone rescaling (differences <= 0.001 come from tie-breaking).",
 f"* **Clustering quality.** Silhouette ~{km_scan.set_index('k').loc[K_CHOSEN, 'Silhouette']:.2f} (K-Means) vs ~{ag_scan.set_index('k').loc[K_CHOSEN, 'Silhouette']:.2f} (Ward) at K={K_CHOSEN}: K-Means gives tighter, better-separated clusters (lower SSE, higher silhouette); both indicate weak structure.",
]
# render the sentences as formatted text
display(Markdown("\n".join(lines)))
""", "Writes the discussion automatically from the computed results (ranking, baseline, Recall, threshold trade-off, scaling, clustering quality), so no number is typed by hand.")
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

# ===================================================================== PART 6
md(r"""
# Part 6 — Final Results Tables
All key results of the project in one place, as tables. Every number below is read from the variables computed above.
""")
code(r"""
# metric columns for the final table
final_cols = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "PR_AUC", "CV_AUC"]
# final classification table: metrics per model on the 154-patient test set
final_cls = cmp[final_cols].round(3)
# confusion-matrix counts per model
final_cm = cmp[["TP", "FP", "TN", "FN"]].astype(int)
# heading
display(Markdown(f"### Table 1 — Classification metrics (test set, {len(y_test)} patients, threshold 0.5)"))
# show the metrics
display(final_cls)
# heading
display(Markdown("### Table 2 — Confusion-matrix counts per model (TP = diabetic found, FN = diabetic missed)"))
# show the counts
display(final_cm)
# save both as one CSV
save_table(final_cls.join(final_cm), "final_classification_results")
""", "Final results, part 1: the classification metrics table and the confusion-matrix counts of every model.")
code(r"""
# tuned hyper-parameters and CV AUC of every model
final_tune = tune_tab.set_index("model")[["scaling", "best_params", "cv_auc_mean", "cv_auc_std"]]
# heading
display(Markdown("### Table 3 — Tuned hyper-parameters (5-fold stratified CV on the training set)"))
# show them
display(final_tune)
# heading
display(Markdown(f"### Table 4 — Decision-threshold trade-off for the selected model ({selected})"))
# show the threshold table
display(thr.round(3))
# heading
display(Markdown("### Table 5 — Illustrative risk bands vs actual outcome (test set)"))
# show the risk-band table
display(band)
""", "Final results, part 2: the tuned hyper-parameters, the threshold trade-off of the selected model and the risk-band table.")
code(r"""
# outlier summary per method
final_out = out_table[["method", "threshold", "flagged_records", "flagged_pct", "flagged_cells"]].set_index("method")
# heading
display(Markdown("### Table 6 — Outlier detection (cleaned data, default thresholds)"))
# show it
display(final_out)
# heading
display(Markdown(f"### Table 7 — Clustering comparison (K = {K_CHOSEN})"))
# show the clustering comparison
display(clu_cmp)
# heading
display(Markdown("### Table 8 — K-Means clusters: size and diabetic share (post-hoc)"))
# show the cluster-vs-outcome table
display(ok_km)
# heading
display(Markdown("### Table 9 — Effect of scaling on classification (CV ROC-AUC)"))
# model x scaler table of CV AUC
display(scal.pivot(index="model", columns="scaling", values="cv_auc").round(3))
""", "Final results, part 3: outlier detection, clustering comparison, the clusters vs the real outcome, and the effect of scaling.")

md("# Summary of generated artefacts")
code(r"""
# every saved figure
figs = sorted(p.name for p in C.FIGURES.glob("*.png"))
# every saved table
tabs = sorted(p.name for p in C.TABLES.glob("*.*"))
# every saved model file
mods = sorted(p.name for p in C.MODELS.glob("*.*"))
# list the figures
print(f"{len(figs)} figures:", *figs, sep="\n  ")
# list the tables
print(f"\n{len(tabs)} tables:", *tabs, sep="\n  ")
# list the model files
print(f"\n{len(mods)} model files:", *mods, sep="\n  ")
""", "Lists every figure, table and model file the notebook produced.")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "Diabetes_Data_Mining.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("Wrote", out, "with", len(cells), "cells")
