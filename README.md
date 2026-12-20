# Diabetes Risk Analysis & Patient Segmentation Using Data Mining Techniques

An end-to-end, reproducible data-mining project on the **Pima Indians Diabetes Database**:
data cleaning, exploratory visualisation, **outlier detection** (SD / IQR / Z-score),
**classification** (Logistic Regression, KNN, Decision Tree, Random Forest, SVM),
**clustering** (K-Means, Agglomerative / Ward), algorithm comparison, a **Streamlit GUI**
and an automatically generated **PDF report**.

> **Educational tool, not a medical device.** The data describe one specific population
> (women of Pima Indian heritage, aged ≥ 21). Model probabilities and "risk bands" are
> illustrative model scores, **not** clinically validated risk estimates.

## Dataset

| | |
|---|---|
| Name | Pima Indians Diabetes Database (NIDDK; UCI ML Repository / Kaggle) |
| Kaggle | https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database |
| File used | https://raw.githubusercontent.com/Zue77/Pima-Indians-Diabetes-Dataset/main/diabetes.csv → `data/raw/diabetes.csv` |
| Cross-check | https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv → `data/raw/pima-indians-diabetes.data.csv` (values identical) |
| Size | 768 rows × 9 columns (8 features + `Outcome`); 500 non-diabetic, 268 diabetic |

## Folder structure

```
Diabetes_Data_Mining/
├── data/
│   ├── raw/                 original CSV + independent mirror used for verification
│   └── processed/           cleaned (with NaN), imputed, StandardScaler and MinMaxScaler versions
├── notebooks/
│   └── Diabetes_Data_Mining.ipynb   full analysis, executed, outputs saved
├── src/                     reusable modules (used by notebook AND GUI)
│   ├── config.py            paths, features, seed, palette, risk-band cut-offs
│   ├── preprocessing.py     load/validate, zero→NaN, duplicates, plausibility, imputation, scaling, split
│   ├── visualization.py     every figure
│   ├── outlier_detection.py Standard-deviation, IQR, Z-score (+ robust modified Z) and comparison
│   ├── classification.py    leakage-safe pipelines, CV tuning, risk bands, model persistence
│   ├── clustering.py        K-Means, Agglomerative, K scan, profiles, comparison
│   └── evaluation.py        classification & clustering metrics, ROC/PR data
├── app/
│   └── app.py               Streamlit GUI (6 pages)
├── outputs/
│   ├── figures/             36 analysis figures (PNG) + gui/ screenshots of the running app
│   ├── tables/              35 result tables (CSV) + results_summary.json
│   └── models/              5 fitted pipelines (.joblib) + model_manifest.json
├── report/
│   ├── Diabetes_Data_Mining_Report.pdf
│   └── build_report.py      generates the PDF from the executed outputs
├── scripts/
│   ├── build_notebook.py    writes the notebook
│   └── run_all.py           executes the notebook end-to-end, then builds the report
├── tests/test_pipeline.py   pytest sanity tests (10 tests)
├── .streamlit/config.toml   GUI theme
├── CHECKLIST.md             requirements checklist with evidence
├── requirements.txt
└── README.md
```

## Installation

Python 3.10+ (tested on Python 3.11.8, Windows 11).

```bash
cd Diabetes_Data_Mining
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Run the analysis notebook

Interactive:

```bash
jupyter notebook notebooks/Diabetes_Data_Mining.ipynb      # then Kernel → Restart & Run All
```

Or headless, executing every cell and regenerating every figure, table, model **and the PDF report**:

```bash
python scripts/run_all.py              # ≈ 1–2 minutes
python scripts/run_all.py --no-report  # notebook only
python report/build_report.py          # report only (needs the notebook outputs)
```

## Run the Streamlit GUI

```bash
streamlit run app/app.py
```

Run it from the project root. The app opens at **http://localhost:8501** (Streamlit's default).
If that port is busy, pick another one: `streamlit run app/app.py --server.port 8765`.

**Live version:** https://diabetes-data-mining.streamlit.app (Streamlit Community Cloud, deployed
from this repository's `main` branch with Python 3.11; it installs `app/requirements.txt`).

| Page | What it does |
|---|---|
| Dashboard | record counts, class distribution, feature statistics, data preview |
| Data Explorer | upload a CSV (schema-validated) or load the default data; missing values, distributions, correlation heatmap |
| Diabetes Classification | choose algorithm, parameters, scaling → live test-set metrics, confusion matrix, ROC; single-patient form with validation → class, probability, risk band; batch scoring; CSV downloads |
| Outlier Detection | SD / IQR / Z-score with threshold slider and feature selection; counts, %, score histogram, per-feature boxplots with bounds, flagged-records table + CSV |
| Patient Clustering | K-Means or Hierarchical, K, scaling, linkage; SSE, silhouette, PCA plot, sizes, profiles, dendrogram, elbow/silhouette scan, CSV |
| Model Comparison | tunes all classifiers live (≈ 20–30 s first time, then cached); comparison table, ROC/PR curves, metric bars; outlier and clustering comparisons |

An uploaded CSV needs the 8 feature columns. `Outcome` is optional: without it the models are trained on the default data and your file is only scored.

## Tests

```bash
python -m pytest -q tests
```

## Key results (held-out test set, 154 patients; from `outputs/tables/classification_comparison.csv`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Majority baseline | 0.649 | 0.000 | 0.000 | 0.000 | 0.500 | – |
| Logistic Regression | 0.708 | 0.571 | 0.667 | 0.615 | 0.810 | 0.845 |
| KNN | 0.747 | 0.667 | 0.556 | 0.606 | 0.809 | 0.833 |
| Decision Tree | 0.682 | 0.529 | 0.852 | 0.652 | 0.777 | 0.802 |
| Random Forest | 0.747 | 0.615 | 0.741 | 0.672 | 0.819 | 0.841 |
| SVM (RBF) | 0.708 | 0.600 | 0.500 | 0.545 | 0.810 | 0.849 |

Differences of 0.01–0.02 AUC are within the noise of a 154-patient test set. The full discussion is in the notebook (Part 5) and the report (Section 4).

## Reproducibility notes

* Seed 42 is used for the split, the CV folds and every model.
* Leakage control: impossible zeros are converted to NaN without using any statistics. Imputation and scaling are fitted inside the pipeline on training folds only. `Outcome` is never a classifier or clustering input.
* The GUI and the notebook call the same `src/` functions; the GUI's Logistic Regression test metrics match the notebook's exactly.
