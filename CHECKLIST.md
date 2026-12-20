# Requirements checklist

Status: **Completed** (implemented *and* executed/tested), **Not Applicable** (with justification),
**Not Completed**. Evidence points to files in this project. Verified on 2026-12-20 (Python 3.11.8, Windows 11).

## 1–2. Project information and objectives
| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1.1 | Real dataset downloaded, no synthetic data | Completed | `data/raw/diabetes.csv` (768×9); cross-checked value-for-value against an independent mirror (notebook §1.3, `mirrors_identical: true` in `outputs/tables/results_summary.json`) |
| 2.1 | Analyse features associated with diabetes | Completed | correlation table, histograms by Outcome, RF importance, LR coefficients |
| 2.2 | Predict diabetic / non-diabetic class | Completed | 5 classifiers, `outputs/tables/classification_comparison.csv` |
| 2.3 | Model probability + understandable risk bands | Completed | `risk_band()` in `src/classification.py`; `risk_band_vs_actual.csv`; GUI single-patient page |
| 2.4 | Clustering of similar patients | Completed | K-Means + Ward, `cluster_profiles_*.csv` |
| 2.5 | Statistical outlier detection | Completed | `src/outlier_detection.py`, `outlier_method_comparison.csv` |
| 2.6 | Compare algorithms, strengths/weaknesses | Completed | notebook Part 5, report §4 |
| 2.7 | Interactive GUI with upload and analysis | Completed | `app/app.py`; all 6 pages exercised in a browser (see §9 below) |
| 2.8 | Population limitation + "not a diagnosis system" stated | Completed | notebook §1.7, report §1.5, disclaimer on every GUI page |

## 3. Project structure
| Requirement | Status | Evidence |
|---|---|---|
| Required folders and files | Completed | see README "Folder structure"; additions: `scripts/`, `tests/`, `src/config.py`, `CHECKLIST.md` |

## 4. Part 1 – Dataset understanding
| Requirement | Status | Evidence |
|---|---|---|
| Problem, objective, source, description | Completed | notebook §1.1–1.3 |
| Rows/columns, feature descriptions, dtypes | Completed | notebook §1.4–1.5 |
| Target distribution | Completed | `value_counts()` cell, bar and pie charts |
| Why classification / clustering / outlier detection | Completed | notebook §1.6 |
| head(), info(), describe(), shape, value_counts() | Completed | notebook §1.4 (executed outputs) |

## 5. Part 2 – Cleaning and preprocessing
| Requirement | Status | Evidence |
|---|---|---|
| 5.1 isnull().sum(), missing %, visualised | Completed | `missing_after_zero_to_nan.csv`, `02_missing_bar.png`, `02_missing_matrix.png` |
| 5.1 SimpleImputer, median for skewed, mean only when justified | Completed | skew rule: only BloodPressure gets the mean (`imputation_strategy.csv`) |
| 5.1 Zeros in Glucose/BP/Skin/Insulin/BMI handled; Pregnancies=0 kept | Completed | `zero_value_audit.csv`; asserted in `tests/test_pipeline.py::test_zero_handling` |
| 5.2 ID-like / constant columns checked, nothing wrongly removed | Completed | notebook §2.3 (none found, none removed) |
| 5.3 duplicated(), count, removal, remaining records | Completed | 0 duplicates, 768 remain |
| 5.4 Boxplots, IQR/statistical outliers, valid vs impossible, decisions explained | Completed | `02_boxplots_raw.png`, `02_boxplots_before_after.png`, `plausibility_check.csv`, notebook §2.5 |
| 5.5 Unscaled + StandardScaler (+ MinMax) versions | Completed | `data/processed/diabetes_{unscaled,standard,minmax}.csv` |
| 5.5 Effect of scaling on classification and clustering | Completed | `scaling_effect_classification.csv`, `05_scaling_effect_*.png`, `clustering_comparison.csv` |
| 5.5 No leakage: transforms fit on training only | Completed | pipelines; `test_pipeline_fits_on_train_only` checks the imputer median equals the training median |
| 5.6 Strip whitespace, normalise categoricals, verify dtypes | Completed | `clean_inconsistent()`; no categorical columns exist |
| 5.7 Features in columns, samples in rows, index reset/validated | Completed | assertions in notebook §2.7 |
| 5.8 Encoding documented | Not Applicable | no categorical variables; target already 0/1 (explained in notebook §2.6) |

## 6. Part 3 – Visualisation (all saved in `outputs/figures/`, each interpreted)
| # | Visualisation | Status | File |
|---|---|---|---|
| 1 | Line plot | Not Applicable | no time axis exists; documented in `03_line_plot_not_applicable.png` and notebook §3.1 |
| 2 | Bar chart of class counts | Completed | `03_class_bar.png` |
| 3 | Histograms of all features | Completed | `03_histograms_by_outcome.png` |
| 4 | Q-Q plot | Completed | `03_qq_plots.png` (Glucose, Insulin, BMI) |
| 5 | Pie chart | Completed | `03_class_pie.png` |
| 6 | Boxplots before/after cleaning | Completed | `02_boxplots_raw.png`, `02_boxplots_before_after.png` |
| 7 | Scatter Glucose vs BMI by Outcome | Completed | `03_scatter_glucose_bmi.png` |
| 8 | Bubble plot (size = Age) | Completed | `03_bubble_glucose_bmi_age.png` |
| 9 | Outlier-score histograms with thresholds | Completed | `04A_outlier_score_*.png` |
| 10 | Correlation heatmap | Completed | `03_correlation_heatmap.png` |
| 11 | Pairplot | Completed | `03_pairplot.png` |

## 7. Part 4 – Data-mining models
| Requirement | Status | Evidence |
|---|---|---|
| 7.1 SD, IQR, Z-score with concept, implementation, configurable thresholds | Completed | `src/outlier_detection.py`; GUI sliders; definitions checked in `test_outlier_methods_match_definitions` |
| 7.1 Count / % flagged, visualised, comparison table, limitations | Completed | `outlier_method_comparison.csv`, `outlier_method_agreement.csv`, `outlier_threshold_sensitivity.csv`, notebook §4A |
| 7.1 Outlier ≠ diabetic | Completed | stated in notebook, report and GUI; cross-tab marked exploratory |
| 7.2 ≥ 4 classifiers (LR, KNN, DT, RF, SVM) | Completed | all 5 trained, tuned and evaluated |
| 7.2 Stratified split 80/20, random_state 42 | Completed | `split_xy()`; stratification tested |
| 7.2 Pipelines, StandardScaler where useful, isolated test set | Completed | `build_pipeline()` |
| 7.2 Class imbalance handled | Completed | stratification + `class_weight="balanced"` (LR/DT/RF/SVM), distance-weighted KNN |
| 7.2 CV hyperparameter tuning | Completed | `classification_cv_tuning.csv` |
| 7.2 Outputs: class, probability, documented risk bands | Completed | `predict_with_bands()`; bands 0.30 / 0.60, labelled illustrative |
| 7.3 Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix per model | Completed | `classification_comparison.csv`, `04B_confusion_matrices.png` |
| 7.3 ROC curves on the same axes, PR curves, classification reports | Completed | `04B_roc_curves.png`, `04B_pr_curves.png`, `classification_report_*.csv` |
| 7.3 Comparison table and metric bar chart | Completed | `04B_metric_comparison_bars.png` |
| 7.3 Tree feature importance, LR coefficients | Completed | `feature_importance_*.csv`, `logistic_regression_coefficients.csv` |
| 7.3 Recall / false negatives discussed | Completed | notebook §5.5, report §4.3, `threshold_tradeoff_selected_model.csv` |
| 7.3 Metric calculations verified | Completed | hand-computed TP/FP/TN/FN metrics and rank-based AUC asserted equal to sklearn (notebook §4B) |
| 7.4 K-Means + Hierarchical, Outcome excluded, StandardScaler | Completed | `src/clustering.py`; `test_clustering_excludes_outcome` |
| 7.4 Scaled vs unscaled, multiple K, elbow, silhouette, dendrogram | Completed | `kmeans_k_scan.csv`, `agglomerative_k_scan.csv`, `04C_*` figures, `05_pca_unscaled_kmeans.png` |
| 7.4 SSE, silhouette, sizes, profiles in original units | Completed | `clustering_comparison.csv`, `cluster_profiles_*.csv`, `04C_cluster_sizes.png` |
| 7.4 PCA plots, distribution bars, profile comparisons | Completed | `04C_pca_clusters.png`, `04C_profiles_*.png` |
| 7.4 Post-hoc Outcome comparison, cluster meaning explained | Completed | `cluster_vs_outcome_*.csv`, notebook §4C |
| Apriori | Not Applicable | all variables are continuous; the brief allows omitting it (justified in report §1.4) |

## 8. Part 5 – Results and comparison
| Requirement | Status | Evidence |
|---|---|---|
| Items 1–9 (tables, curves, bars, outlier and clustering comparisons, scaling) | Completed | notebook Part 5; report §4 |
| Discussion of best model, Recall, trade-offs, scaling, clustering quality, limitations | Completed | generated from measured values (notebook §5.5) |

## 9. Part 6 – GUI (Streamlit), tested in a browser on 2026-12-20
| Requirement | Status | Evidence / test performed |
|---|---|---|
| Dashboard | Completed | totals 768 / 268 / 500, class chart, stats, preview (`gui_01_dashboard.jpg`) |
| Data Explorer: upload, default, preview, missing, distributions, heatmap | Completed | a valid 60-row CSV without Outcome loaded; a CSV missing `Insulin` was rejected with a clear message; all 4 tabs rendered |
| Classification: algorithm, parameters, scaling, prediction, probability, band, metrics | Completed | LR metrics matched the notebook exactly; patient Age 18 rejected; valid patient → Diabetic, 90.2 %, High (independently reproduced in code: p = 0.9025) |
| Single-patient input validation | Completed | plausible-range and age ≥ 21 checks; zero = missing for the five measurement fields |
| Outlier page: method, threshold, counts, %, table, score plot, boxplots | Completed | IQR k=1.5 → 84 records (10.94 %), equal to the notebook; slider to k=3 → 15 records |
| Clustering page: method, K, scaling, labels, PCA, profiles, sizes, SSE, silhouette | Completed | K-Means SSE 4,336 / sil 0.195 and Ward 4,710 / 0.125, equal to the notebook |
| Model Comparison page | Completed | all 5 models tuned live; table, ROC, PR, bars; outlier and clustering tabs render |
| CSV downloads (predictions, flagged records, clusters, comparisons) | Completed* | buttons render on every page and their CSV content is produced by tested functions. *The browser "save file" click itself was not exercised in the automated test (it would write a file into the user's Downloads folder). |
| No hard-coded results; GUI calls the algorithms | Completed | all values computed from `src/` at runtime |
| Error handling | Completed | schema errors, invalid inputs and page-level exceptions show readable messages (a stale-module error during development was caught and displayed, not crashed) |
| Responsive layout | Completed | `layout="wide"` with columns; checked at ≈1200 px and 1400 px widths. Not checked on a phone-sized screen. |
| Works without the notebook | Completed | the app trains its own models from `src/`; it only optionally reads tuned defaults from `outputs/models/model_manifest.json` |

## 10. Part 7 – PDF report
| Requirement | Status | Evidence |
|---|---|---|
| Section 1 Problem domain & objectives | Completed | `report/Diabetes_Data_Mining_Report.pdf` §1 |
| Section 2 Project steps summary | Completed | §2 |
| Section 3 Source code (headings, comments, key snippets) | Completed | §3, snippets extracted automatically from the real files |
| Section 4 Visualisations, results tables, interpretations, GUI screenshots | Completed | §4 (39 figures, 19 tables, 7 real GUI screenshots) |
| Generated from executed results | Completed | `report/build_report.py` reads `outputs/` only; regenerated by `scripts/run_all.py` |

## 11–13. Technical, README and QA
| Requirement | Status | Evidence |
|---|---|---|
| Listed libraries, modular code, consistent seeds, no duplicated logic | Completed | `src/` modules shared by notebook, GUI and report |
| requirements.txt | Completed | all entries already satisfied in the test environment (`pip install --dry-run`). A fresh virtual-environment install was **not** performed. |
| Models and preprocessing pipelines saved | Completed | `outputs/models/*.joblib` (reload check asserted in notebook) |
| README with overview, source, structure, install, notebook, GUI, dependencies | Completed | `README.md` |
| QA 1 Dataset verified | Completed | shape, class counts, mirror equality |
| QA 2 Every notebook cell executed | Completed | `scripts/run_all.py`: 50/50 code cells, 0 errors |
| QA 3 Errors/warnings affecting correctness fixed | Completed | fixed during development: SVM class vs probability inconsistency, unfitted-passthrough pipeline bug, wrong per-feature outlier sentence. The remaining loky "resource_tracker KeyError" messages appear only at kernel shutdown on Windows and do not affect results. |
| QA 4 Every algorithm tested | Completed | notebook run + `tests/test_pipeline.py` (10 passed) |
| QA 5 Evaluation calculations verified | Completed | hand calculation in notebook; `test_metrics_by_hand` |
| QA 6 All visualisations saved | Completed | 36 PNGs in `outputs/figures/` + 7 GUI screenshots |
| QA 7–8 Streamlit run; all pages and controls tested | Completed | see §9 |
| QA 9 PDF generated successfully | Completed | 30 pages; rendered and visually checked; no missing glyphs |
| QA 10 Runs via README instructions | Completed (in the existing environment) | `python scripts/run_all.py`, `streamlit run app/app.py`, `python -m pytest -q tests` all run as documented |
| QA 11 All required files included | Completed | see the ZIP listing |
| QA 12 Final ZIP | Completed | `D:\Downloads\Diabetes_Data_Mining.zip` |
| QA 13 GitHub repository | Completed | https://github.com/Mohab-Refaai/Diabetes_Data_Mining (public, branch `main`) |
| QA 14 Streamlit Community Cloud deployment | Completed | https://diabetes-data-mining.streamlit.app (Python 3.11, `app/requirements.txt`); all 6 pages opened with no errors; Dashboard, LR/SVM test metrics, clustering (SSE 4,336, silhouette 0.195), outliers (SD 195 records) and Model Comparison best params match the notebook |
| QA 15 Commented notebook | Completed | every code cell preceded by a *What this cell does* note (53/53) and every statement commented (checked by script: 0 uncommented); original 50 cells unchanged in code (AST comparison); Part 6 final results tables added; re-executed: 53/53 cells, 0 errors, identical results |
| QA 16 Report additions | Completed | Executive Summary with results tables, §3.7 commented notebook excerpt, §4.7 live links + GUI requirement table, Appendix A requirements coverage; 34 pages, rendered pages reviewed |

## Known limitations
* Single, small, population-specific dataset and one train/test split (CV is used for tuning). There is no external validation.
* Insulin and SkinThickness are heavily imputed (≈ 49 % and ≈ 30 % missing).
* Risk bands are illustrative cut-offs, not clinically calibrated.
* Clustering structure is weak (silhouette ≈ 0.2).
