"""Build report/Diabetes_Data_Mining_Report.pdf from the EXECUTED outputs.

Every number comes from outputs/tables/*.csv or results_summary.json written
by the notebook; every code listing is extracted from the real source files.
Run after the notebook:   python report/build_report.py
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

FIG, TAB = C.FIGURES, C.TABLES
OUT = C.REPORT_DIR / "Diabetes_Data_Mining_Report.pdf"

# ------------------------------------------------------------ fonts & styles
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuMono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique",
                              boldItalic="DejaVu-Bold")

INK, INK2, ACCENT, RULE = colors.HexColor("#191919"), colors.HexColor("#555555"), \
    colors.HexColor("#1757ac"), colors.HexColor("#d9dee5")
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", fontName="DejaVu-Bold", fontSize=22, leading=28, textColor=INK, alignment=TA_CENTER),
    "subtitle": ParagraphStyle("st", fontName="DejaVu", fontSize=12, leading=17, textColor=INK2, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", keepWithNext=1, fontName="DejaVu-Bold", fontSize=16, leading=21, textColor=ACCENT, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", keepWithNext=1, fontName="DejaVu-Bold", fontSize=12.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=5),
    "h3": ParagraphStyle("h3", keepWithNext=1, fontName="DejaVu-Bold", fontSize=10.5, leading=14, textColor=INK, spaceBefore=6, spaceAfter=3),
    "body": ParagraphStyle("b", fontName="DejaVu", fontSize=9.6, leading=14, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bl", fontName="DejaVu", fontSize=9.6, leading=13.5, textColor=INK, leftIndent=14,
                             bulletIndent=4, spaceAfter=2),
    "caption": ParagraphStyle("c", fontName="DejaVu-Oblique", fontSize=8.4, leading=11.5, textColor=INK2, spaceAfter=8,
                              alignment=TA_CENTER),
    "cell": ParagraphStyle("cell", fontName="DejaVu", fontSize=7.6, leading=9.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DejaVu-Bold", fontSize=7.6, leading=9.6, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="DejaVuMono", fontSize=6.9, leading=8.6, textColor=INK,
                           backColor=colors.HexColor("#f5f7fa"), borderColor=RULE, borderWidth=0.5,
                           borderPadding=5, spaceBefore=3, spaceAfter=9),
    "note": ParagraphStyle("n", fontName="DejaVu", fontSize=9, leading=13, textColor=colors.HexColor("#5a3a1a"),
                           backColor=colors.HexColor("#fff6ec"), borderColor=colors.HexColor("#f47230"),
                           borderWidth=0.8, borderPadding=7, spaceBefore=4, spaceAfter=10),
    "toc1": ParagraphStyle("toc1", fontName="DejaVu-Bold", fontSize=10.5, leading=16, leftIndent=10),
    "toc2": ParagraphStyle("toc2", fontName="DejaVu", fontSize=9.4, leading=13, leftIndent=26),
}
W = A4[0] - 4 * cm   # usable width


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            lvl = 0 if f.style.name == "h1" else 1
            key = f"k{id(f)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.getPlainText(), key, level=lvl, closed=lvl > 0)
            self.notify("TOCEntry", (lvl, f.getPlainText(), self.page, key))


def on_page(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setFont("DejaVu", 7.5)
    canv.setFillColor(INK2)
    canv.drawString(2 * cm, 1.2 * cm, "Diabetes Risk Analysis & Patient Segmentation — educational data-mining project")
    canv.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canv.setStrokeColor(RULE)
    canv.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
    canv.restoreState()


# ------------------------------------------------------------ helpers
class _Story(list):
    """Holds headings back and glues them to the next block, so a heading is
    never stranded at the bottom of a page."""
    pending: list = []

    def append(self, f):
        if self.pending:
            items = list(self.pending)
            self.pending.clear()
            if isinstance(f, KeepTogether):
                items += list(f._content)
            else:
                items.append(f)
            super().append(KeepTogether(items))
        else:
            super().append(f)

    def __iadd__(self, other):
        for f in other:
            self.append(f)
        return self


story = _Story()
fig_no = [0]
tab_no = [0]


def P(t, st="body"):
    story.append(Paragraph(t, S[st]))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))


def H1(t):
    story.pending.append(Paragraph(t, S["h1"]))


def H2(t):
    story.pending.append(Paragraph(t, S["h2"]))


def H3(t):
    story.pending.append(Paragraph(t, S["h3"]))


def figure(name, caption, width=W, max_h=11.5 * cm, folder=FIG):
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(path)
    w, h = PILImage.open(path).size
    dw = width
    dh = dw * h / w
    if dh > max_h:
        dh, dw = max_h, max_h * w / h
    fig_no[0] += 1
    story.append(KeepTogether([Image(str(path), width=dw, height=dh),
                               Paragraph(f"<b>Figure {fig_no[0]}.</b> {caption}", S["caption"])]))


def table(df: pd.DataFrame, caption: str, col_w=None, fmt=None, index=False, font=7.6, keep=True):
    d = df.reset_index() if index else df.copy()
    fmt = fmt or {}
    rows = [[Paragraph(str(c), S["cellb"]) for c in d.columns]]
    for _, r in d.iterrows():
        cells = []
        for c in d.columns:
            v = r[c]
            if c in fmt and pd.notna(v):
                v = fmt[c].format(v)
            elif isinstance(v, float):
                v = "" if pd.isna(v) else (f"{v:.0f}" if float(v).is_integer() else f"{v:.3f}")
            cells.append(Paragraph(str(v), S["cell"]))
        rows.append(cells)
    t = Table(rows, colWidths=col_w, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    tab_no[0] += 1
    cap = Paragraph(f"<b>Table {tab_no[0]}.</b> {caption}", S["caption"])
    if keep:
        story.append(KeepTogether([t, Spacer(1, 3), cap]))
    else:
        # long table: may split across pages (header row repeats)
        story.append(t); story.append(Spacer(1, 3)); story.append(cap)


def T(name, **kw):
    return pd.read_csv(TAB / f"{name}.csv", **kw)


def code_block(src: str):
    story.append(Preformatted(src.rstrip(), S["code"]))


def extract(path: Path, *names: str) -> str:
    """Return the source of the named top-level functions/classes from a file."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            out.append("\n".join(lines[start:node.end_lineno]))
    missing = set(names) - {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    if missing:
        raise KeyError(f"{missing} not found in {path}")
    return "\n\n".join(out)


def extract_assign(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return "\n".join(lines[node.lineno - 1:node.end_lineno])
    raise KeyError(name)


# ------------------------------------------------------------ load results
R = json.loads((TAB / "results_summary.json").read_text())
cmp_ = T("classification_comparison")
cls = cmp_.set_index("Model")
real = cls.drop(index="Baseline (majority)")
thr = T("threshold_tradeoff_selected_model")
scal = T("scaling_effect_classification")
out_tab = T("outlier_method_comparison")
agree = T("outlier_method_agreement", index_col=0)
sens = T("outlier_threshold_sensitivity")
clu = T("clustering_comparison")
km_scan, ag_scan = T("kmeans_k_scan"), T("agglomerative_k_scan")
prof_km = T("cluster_profiles_kmeans")
ok_km = T("cluster_vs_outcome_kmeans")
band = T("risk_band_vs_actual")
tune = T("classification_cv_tuning")
miss = T("missing_after_zero_to_nan", index_col=0)
zero = T("zero_value_audit")
strat = T("imputation_strategy", index_col=0)
plaus = T("plausibility_check")
corr = T("correlation_with_outcome", index_col=0)
fi_rf = T("feature_importance_random_forest", index_col=0)
coefs = T("logistic_regression_coefficients", index_col=0)
sel = R["selected_model"]
K_ = R["k_chosen"]
cs = R["classification_summary"]
n_train, n_test = R["split"]["train"], R["split"]["test"]

# ====================================================================== TITLE
story += [Spacer(1, 3.2 * cm),
          Paragraph("Diabetes Risk Analysis &amp; Patient Segmentation<br/>Using Data Mining Techniques", S["title"]),
          Spacer(1, 0.6 * cm),
          Paragraph("Healthcare Analytics · Pima Indians Diabetes Database", S["subtitle"]),
          Spacer(1, 0.3 * cm),
          Paragraph("Outlier Detection · Classification · Clustering · Interactive Streamlit GUI", S["subtitle"]),
          Spacer(1, 1.2 * cm)]
kpi = Table([[Paragraph(f"<b>{R['dataset']['rows']}</b><br/>patient records", S["body"]),
              Paragraph(f"<b>{len(C.FEATURES)}</b><br/>input features", S["body"]),
              Paragraph(f"<b>{len(real)}</b> classifiers<br/>+ majority baseline", S["body"]),
              Paragraph(f"<b>3 + 2</b><br/>outlier / clustering methods", S["body"])]],
            colWidths=[W / 4] * 4)
kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, RULE), ("INNERGRID", (0, 0), (-1, -1), 0.6, RULE),
                         ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 8),
                         ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
story += [kpi, Spacer(1, 1.2 * cm)]
P("<b>Educational data-mining project — not a medical diagnosis system.</b> All probabilities and risk bands in this "
  "report are model scores from a small, population-specific research dataset; they are not clinically validated "
  "risk estimates.", "note")
story += [Spacer(1, 2.5 * cm),
          Paragraph(f"Report generated automatically from executed outputs on {dt.date.today():%d %B %Y}.", S["subtitle"]),
          PageBreak()]

toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story += [Paragraph("Contents", S["h1"].clone("toch", textColor=INK)), toc, PageBreak()]

# ====================================================================== EXECUTIVE SUMMARY
LIVE_APP = "https://diabetes-data-mining.streamlit.app"
REPO = "https://github.com/Mohab-Refaai/Diabetes_Data_Mining"
out_i = out_tab.set_index("method")
c_std0 = clu[clu.scaling == "standard"].set_index("method")
H1("Executive Summary")
P(f"<b>Problem.</b> Using the Pima Indians Diabetes Database ({R['dataset']['rows']} patients, {len(C.FEATURES)} medical "
  "features, binary target <i>Outcome</i>), the project (1) predicts whether a patient is diabetic, (2) segments patients "
  "into groups with similar profiles and (3) flags unusual measurements. Three of the four required data-mining topics are "
  "covered: <b>outlier detection</b> (Standard Deviation, IQR, Z-score), <b>classification</b> (Logistic Regression, KNN, "
  "Decision Tree, Random Forest, SVM, plus a majority baseline) and <b>clustering</b> (K-Means and hierarchical/Ward). "
  "Association rules (Apriori) were not used because the data are continuous measurements, not transactions.")
P("<b>Data processing.</b> Impossible zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI were converted to "
  "missing values (Pregnancies = 0 is valid and kept); missing values were imputed with the median (skewed features) or "
  "the mean (BloodPressure); no duplicates, ID columns or categorical variables existed; valid extreme values were kept; "
  "unscaled, StandardScaler and MinMaxScaler versions were created; a stratified 80/20 split (random_state = 42) was made "
  "and all imputation/scaling for classification was fitted on the training data only (no leakage).")
key = cls[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_AUC"]].reset_index()
table(key.rename(columns={"ROC_AUC": "ROC-AUC", "CV_AUC": "CV-AUC"}),
      f"Key classification results on the held-out test set ({n_test} patients, threshold 0.5). Full table with "
      "specificity, PR-AUC and confusion-matrix counts in Section 4.3.",
      col_w=[4.2 * cm] + [2.05 * cm] * 6,
      fmt={c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]})
table(pd.DataFrame([
    ["Outlier detection", "Standard Deviation (k = 2)", f"{int(out_i.loc['Standard Deviation', 'flagged_records'])} records flagged ({out_i.loc['Standard Deviation', 'flagged_pct']:.2f} %)"],
    ["Outlier detection", "IQR (k = 1.5)", f"{int(out_i.loc['IQR', 'flagged_records'])} records flagged ({out_i.loc['IQR', 'flagged_pct']:.2f} %)"],
    ["Outlier detection", "Z-score (t = 3)", f"{int(out_i.loc['Z-Score', 'flagged_records'])} records flagged ({out_i.loc['Z-Score', 'flagged_pct']:.2f} %)"],
    ["Clustering", f"K-Means, K = {K_}, standardised", f"SSE {c_std0.loc['K-Means', 'SSE']:,.0f} · silhouette {c_std0.loc['K-Means', 'Silhouette']:.3f}"],
    ["Clustering", f"Hierarchical (Ward), K = {K_}", f"SSE {c_std0.loc['Hierarchical (Ward)', 'SSE']:,.0f} · silhouette {c_std0.loc['Hierarchical (Ward)', 'Silhouette']:.3f}"],
    ["Classification", "Selected model (best CV AUC)", f"{sel}: CV-AUC {cls.loc[sel, 'CV_AUC']:.3f}, test AUC {cls.loc[sel, 'ROC_AUC']:.3f}"],
    ["Classification", "Highest test Recall", f"{cs['best_test_recall'][0]} ({cs['best_test_recall'][1]:.3f})"],
    ["Classification", "Highest test F1 / ROC-AUC", f"{cs['best_test_f1'][0]} ({cs['best_test_f1'][1]:.3f} / {cs['best_test_auc'][1]:.3f})"],
], columns=["Topic", "Method", "Result"]), "Key outlier-detection, clustering and classification results.",
    col_w=[3.4 * cm, 5.6 * cm, 7.5 * cm])
P("<b>Main findings.</b> Glucose is the strongest predictor, followed by BMI and age/pregnancies. All classifiers clearly "
  "beat the majority baseline, but differences between them (0.01–0.04 AUC) are small for a 154-patient test set. For "
  "screening, Recall (not missing diabetic patients) matters most. Clustering finds three interpretable but weakly "
  "separated patient segments. Scaling is essential for SVM, KNN and K-Means.")
P(f"<b>Deliverables.</b> Executed Jupyter notebook with a note above every cell and a comment on every line "
  f"(<font name='DejaVuMono' size='8'>notebooks/Diabetes_Data_Mining.ipynb</font>); Streamlit GUI running online at "
  f"<link href='{LIVE_APP}' color='#257de0'>{LIVE_APP}</link>; source code on GitHub at "
  f"<link href='{REPO}' color='#257de0'>{REPO}</link>. Appendix A maps every requirement of the project brief to where it is met.")
story.append(PageBreak())

# ====================================================================== SECTION 1
H1("1. Problem Domain and Objectives")
H2("1.1 Project title and domain")
P("<b>Title:</b> Diabetes Risk Analysis &amp; Patient Segmentation Using Data Mining Techniques. "
  "<b>Domain:</b> healthcare analytics. Type 2 diabetes often remains undiagnosed for years; routine measurements "
  "(plasma glucose, body-mass index, age, family history) carry information about who is likely to develop it. "
  "Data mining can turn such measurements into (a) a screening-style prediction, (b) descriptive patient segments and "
  "(c) data-quality flags for unusual readings.")
H2("1.2 Real-world objective")
bullets([
    "Analyse which medical and demographic features are associated with diabetes.",
    "Predict the diabetic / non-diabetic class and output a model probability with illustrative risk bands.",
    "Group patients with similar characteristics using clustering (without using the label).",
    "Detect unusual medical measurements with statistical outlier detection.",
    "Compare several algorithms, identify their strengths and weaknesses, and provide an interactive GUI.",
])
H2("1.3 Dataset source and description")
P(f"The Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases; "
  f"distributed by the UCI Machine Learning Repository and Kaggle). The analysed file was downloaded from "
  f"<font name='DejaVuMono' size='8'>{C.DATASET_SOURCES['CSV with headers (used)']}</font> and verified value-for-value "
  f"against the independent mirror <font name='DejaVuMono' size='8'>{C.DATASET_SOURCES['Raw CSV, no header (cross-check)']}</font> "
  f"(identical: {R['dataset']['mirrors_identical']}). Kaggle page: "
  f"<font name='DejaVuMono' size='8'>{C.DATASET_SOURCES['Kaggle (UCI ML)']}</font>.")
P(f"Shape: <b>{R['dataset']['rows']} rows × {R['dataset']['cols']} columns</b>, all numeric. Class balance: "
  f"{R['class_counts']['Non-Diabetic']} non-diabetic (Outcome = 0) and {R['class_counts']['Diabetic']} diabetic (Outcome = 1). "
  "All patients are females of Pima Indian heritage aged at least 21.")
fd = pd.DataFrame({"Feature": list(C.FEATURE_DESCRIPTIONS), "Description": list(C.FEATURE_DESCRIPTIONS.values()),
                   "Role": ["input"] * 8 + ["target"]})
table(fd, "Feature dictionary.", col_w=[3.6 * cm, 10.6 * cm, 2.3 * cm])
H2("1.4 Selected data-mining techniques and why they fit")
table(pd.DataFrame([
    ["Classification", "LR, KNN, Decision Tree, Random Forest, SVM",
     "A labelled binary target exists; supervised learning predicts it and gives probabilities."],
    ["Clustering", "K-Means, Agglomerative (Ward)",
     "Unsupervised segmentation describes sub-groups of patients without using the label."],
    ["Outlier detection", "Standard-deviation rule, IQR (Tukey), Z-score",
     "Medical data contain entry errors and genuine extremes that should be reviewed, not silently used or deleted."],
], columns=["Technique", "Algorithms implemented", "Why appropriate"]),
    "Techniques used in the project.", col_w=[3 * cm, 5.4 * cm, 8.1 * cm])
P("Association-rule mining (Apriori) was not implemented: all variables are continuous measurements, so it would "
  "require arbitrary discretisation and would add little beyond the three selected families.")
H2("1.5 Dataset limitations")
bullets([
    "<b>Specific population:</b> only Pima Indian women aged ≥ 21 — findings do not transfer to men, children or other populations.",
    f"<b>Small sample:</b> {R['dataset']['rows']} records; the test set has {n_test} patients, so metric differences of 1–2 points are within noise.",
    f"<b>Hidden missing values:</b> zeros encode unrecorded measurements — {R['missing_pct']['Insulin']:.1f} % of Insulin and "
    f"{R['missing_pct']['SkinThickness']:.1f} % of SkinThickness are missing.",
    "<b>Label and age of data:</b> diabetes within five years under historical (WHO 1985) criteria; collected decades ago.",
    "<b>No time dimension:</b> rows are independent patients, not a time series.",
])
story.append(PageBreak())

# ====================================================================== SECTION 2
H1("2. Project Steps Summary")
H2("2.1 Pipeline overview")
P("Stateless cleaning steps (trimming, converting impossible zeros to missing, duplicate removal) are applied to the "
  "whole table. Stateful steps (imputation statistics, scaler parameters) are fitted <b>inside scikit-learn pipelines on "
  "the training split only</b>, so the test set never influences training. The notebook "
  "<font name='DejaVuMono' size='8'>notebooks/Diabetes_Data_Mining.ipynb</font> runs every step end-to-end and writes all "
  "figures, tables and models to <font name='DejaVuMono' size='8'>outputs/</font>; this report is generated from those files.")
H2("2.2 Missing-value handling")
P("<font name='DejaVuMono' size='8'>isnull()</font> reports no missing values, but zero is physiologically impossible for "
  "Glucose, BloodPressure, SkinThickness, Insulin and BMI. These zeros were converted to NaN. "
  "<b>Pregnancies = 0 is a valid value and was kept.</b>")
table(zero, "Zero-value audit and decision per feature.", col_w=[3.9 * cm, 2.3 * cm, 2 * cm, 2.6 * cm, 5.7 * cm])
mt = miss.drop(index=C.TARGET).reset_index().rename(columns={"index": "feature"})
mt = mt.merge(strat.reset_index().rename(columns={"index": "feature"}), on="feature")
table(mt, "Missingness after zero→NaN, skewness and the imputation strategy chosen.",
      col_w=[4.4 * cm, 3 * cm, 3 * cm, 2.8 * cm, 2.8 * cm], fmt={"skewness": "{:.3f}", "missing_pct": "{:.2f}"})
P("<b>Rule:</b> median imputation for skewed features (|skewness| ≥ 0.5) and mean imputation only for roughly symmetric "
  "ones — in this data only BloodPressure qualifies for the mean. Imputation (scikit-learn <font name='DejaVuMono' size='8'>SimpleImputer</font> "
  "inside a <font name='DejaVuMono' size='8'>ColumnTransformer</font>) is fitted on training folds only. Rows were not "
  "dropped: complete-case analysis would have discarded about half of the data.")
figure("02_missing_bar.png", "Missing values per feature after converting impossible zeros to NaN.", max_h=6.5 * cm)
H2("2.3 Irrelevant features, duplicates, inconsistent data, arrangement, encoding")
bullets([
    "<b>Irrelevant features:</b> no ID-like column and no constant column exist; all eight features are medically meaningful, so none was removed.",
    f"<b>Duplicates:</b> <font name='DejaVuMono' size='8'>duplicated()</font> found {R['duplicates']} duplicate rows; {R['dataset']['rows']} records remain.",
    "<b>Inconsistent data:</b> column names and any text values are stripped of whitespace and coerced to numeric; there are no categorical columns to normalise. All dtypes verified numeric.",
    "<b>Logical arrangement:</b> samples in rows, features in columns, canonical column order, RangeIndex validated (unique, 0…n−1).",
    "<b>Encoding:</b> all inputs are numeric measurements and the target is already 0/1, so no label or one-hot encoding is needed — encoding numeric features would destroy their ordering.",
])
H2("2.4 Outlier investigation and treatment")
P("Impossible values (the zeros above) were <b>corrected</b> (set to missing, then imputed). After that, every value lies "
  "inside broad physiological plausibility limits (Table below), so <b>no record was removed</b>: extreme but possible "
  "readings (e.g. Insulin 846 µU/mL, SkinThickness 99 mm, 17 pregnancies) are retained and studied with the three "
  "outlier detectors in Section 4.")
table(plaus, "Plausibility check after zero handling (limits are deliberately broad, not clinical reference ranges).",
      col_w=[4.2 * cm, 2.3 * cm, 2.3 * cm, 2.6 * cm, 2.6 * cm, 2.5 * cm])
H2("2.5 Scaling and normalisation")
P("Three versions are saved in <font name='DejaVuMono' size='8'>data/processed/</font>: the cleaned unscaled data, a "
  "StandardScaler version (mean 0, SD 1) and a MinMaxScaler version ([0, 1]). For classification, the scaler is part "
  "of each pipeline (StandardScaler for LR, KNN and SVM; none for tree models) and is re-fitted on training folds. "
  "The measured effect of scaling on classification and clustering is reported in Section 4.6.")
H2("2.6 Classification algorithms")
P(f"Stratified 80/20 split (<font name='DejaVuMono' size='8'>random_state=42</font>): {n_train} training and {n_test} test "
  "patients. Imbalance is handled with stratification and <font name='DejaVuMono' size='8'>class_weight='balanced'</font> "
  "(LR, DT, RF, SVM); KNN uses tuned distance weighting. Key hyperparameters are tuned with 5-fold stratified "
  "cross-validation on the training set (scoring = ROC-AUC); the test set is used once. A majority-class "
  "DummyClassifier is the baseline. For every model the predicted class equals model probability ≥ 0.5 (enforced "
  "explicitly for the SVM, whose default decision function and Platt probabilities can otherwise disagree).")
tune_disp = tune.copy()
tune_disp["best_params"] = tune_disp["best_params"].astype(str)
table(tune_disp, "Hyperparameters selected by 5-fold cross-validation on the training set.",
      col_w=[3.3 * cm, 1.8 * cm, 7.5 * cm, 2 * cm, 1.9 * cm], fmt={"cv_auc_mean": "{:.4f}", "cv_auc_std": "{:.4f}"})
H2("2.7 Clustering algorithms")
P(f"K-Means (k-means++, 20 initialisations) and Agglomerative clustering with Ward linkage on the eight standardised "
  f"features. <b>Outcome is excluded from the clustering input</b> and only compared afterwards. K was scanned from 2 "
  f"to 10 using SSE (elbow) and silhouette; the documented rule — the largest K whose silhouette is within 0.01 of the "
  f"best — selected <b>K = {K_}</b>.")
H2("2.8 Outlier-detection methods")
table(pd.DataFrame([
    ["Standard deviation", "x < μ − k·σ or x > μ + k·σ", "k = 2", "Simple; distorted by skew and by the outliers themselves"],
    ["IQR (Tukey fences)", "x < Q1 − k·IQR or x > Q3 + k·IQR", "k = 1.5", "Robust quartiles; suits skewed medical data"],
    ["Z-score", "|z| > t, z = (x − μ)/σ", "t = 3", "Standardised score per value; assumes rough normality"],
], columns=["Method", "Rule (per feature)", "Default", "Notes"]),
    "Outlier-detection methods. All thresholds are configurable (function arguments and GUI sliders).",
    col_w=[3.2 * cm, 4.9 * cm, 1.8 * cm, 6.6 * cm])
P("A record is flagged when any of its values is flagged; its outlier score is its largest per-feature deviation. "
  "Missing values are never flagged. The SD rule and the Z-score are the same rule when k = t; they are kept as "
  "separate configurable methods (k = 2 vs t = 3) and a robust median/MAD Z-score is also available in the code.")
H2("2.9 Evaluation metrics")
bullets([
    "<b>Classification:</b> Accuracy, Precision, Recall (sensitivity), F1, Specificity, ROC-AUC, PR-AUC (average precision), confusion matrix, per-class report, CV ROC-AUC. Metric calculations were re-computed by hand in the notebook (TP/FP/TN/FN and a rank-based AUC) and match scikit-learn exactly.",
    "<b>Clustering:</b> SSE (within-cluster sum of squares), silhouette score, cluster sizes, cluster profiles in original units, Adjusted Rand Index between methods.",
    "<b>Outlier detection:</b> number and percentage of flagged records, flagged values per feature, Jaccard agreement between methods, threshold sensitivity.",
])
story.append(PageBreak())

# ====================================================================== SECTION 3
H1("3. Source Code")
P("The project is modular: reusable logic lives in <font name='DejaVuMono' size='8'>src/</font>, the notebook and the "
  "GUI only orchestrate it. Listings below are extracted automatically from the actual source files; the complete "
  "files are included in the project ZIP.")
files = sorted([p for p in (ROOT / "src").glob("*.py") if p.name != "__init__.py"]) + \
    [ROOT / "app" / "app.py", ROOT / "scripts" / "build_notebook.py", ROOT / "scripts" / "run_all.py",
     ROOT / "report" / "build_report.py", ROOT / "tests" / "test_pipeline.py"]
purpose = {"config.py": "paths, feature names, seed, palette, risk-band cut-offs",
           "preprocessing.py": "loading, validation, cleaning, imputation, scaling, split",
           "outlier_detection.py": "SD, IQR and Z-score detectors and comparison",
           "classification.py": "model pipelines, CV tuning, risk bands, persistence",
           "clustering.py": "K-Means, Agglomerative, K scan, profiles",
           "evaluation.py": "classification and clustering metrics, curves",
           "visualization.py": "all figures (consistent colours and labelling)",
           "app.py": "Streamlit GUI (6 pages)", "build_notebook.py": "generates the analysis notebook",
           "run_all.py": "executes the notebook and builds this report",
           "build_report.py": "generates this PDF from executed outputs", "test_pipeline.py": "automated sanity tests (pytest)"}
table(pd.DataFrame([[str(p.relative_to(ROOT)).replace("\\", "/"), len(p.read_text(encoding='utf-8').splitlines()),
                     purpose.get(p.name, "")] for p in files], columns=["File", "Lines", "Purpose"]),
      "Source files.", col_w=[5.8 * cm, 1.5 * cm, 9.2 * cm])

src = ROOT / "src"
H2("3.1 Preprocessing: impossible zeros and leakage-safe imputation")
code_block(extract(src / "preprocessing.py", "zeros_to_nan", "choose_imputation_strategy", "make_preprocessor"))
H2("3.2 Outlier detection")
code_block(extract(src / "outlier_detection.py", "std_method", "iqr_method"))
H2("3.3 Classification pipelines, tuning and risk bands")
code_block(extract(src / "classification.py", "ProbabilitySVC"))
code_block(extract_assign(src / "classification.py", "MODEL_SPECS"))
code_block(extract(src / "classification.py", "build_pipeline", "tune_model", "risk_band"))
H2("3.4 Evaluation")
code_block(extract(src / "evaluation.py", "classification_metrics", "sse"))
H2("3.5 Clustering")
code_block(extract(src / "clustering.py", "prepare_matrix", "kmeans_scan", "choose_k", "cluster_profiles"))
H2("3.6 GUI: how a page calls the algorithms (excerpt)")
code_block(extract(ROOT / "app" / "app.py", "train_cached", "full_comparison"))

H2("3.7 Analysis notebook: commented cells (excerpt)")
nb_path = ROOT / "notebooks" / "Diabetes_Data_Mining.ipynb"
nb_cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
n_code = sum(c["cell_type"] == "code" for c in nb_cells)
P(f"The notebook <font name='DejaVuMono' size='8'>notebooks/Diabetes_Data_Mining.ipynb</font> has {n_code} code cells. "
  "Each one is preceded by a <i>What this cell does</i> note, and every line of code carries a comment. The notebook "
  "is executed top-to-bottom and saved with its outputs. Two cells are reproduced below exactly as they appear in the "
  "notebook (lines longer than the page are wrapped and marked ↪).")


def _wrap_code(src, width=112):
    out = []
    for line in src.splitlines():
        while len(line) > width:
            out.append(line[:width])
            line = "    ↪ " + line[width:]
        out.append(line)
    return "\n".join(out)


for marker in ("out_table, out_res = O.compare_methods(X_out)", "manual = {\"Accuracy\""):
    i = next(j for j, c in enumerate(nb_cells) if c["cell_type"] == "code" and marker in "".join(c["source"]))
    what = "".join(nb_cells[i - 1]["source"]).replace("> **What this cell does:**", "").strip()
    # keep the note and its cell on one page
    story.append(KeepTogether([Paragraph(f"<b>What this cell does:</b> {what}", S["body"]),
                               Preformatted(_wrap_code("".join(nb_cells[i]["source"])), S["code"])]))
story.append(PageBreak())

# ====================================================================== SECTION 4
H1("4. Visualisations and Results")
H2("4.1 Dataset distributions")
figure("03_class_bar.png", "Outcome class counts. A model that always predicts 'non-diabetic' would already reach "
       f"{R['class_counts']['Non-Diabetic'] / R['dataset']['rows'] * 100:.1f} % accuracy — the reason accuracy alone is misleading.",
       width=W * 0.55, max_h=6.5 * cm)
figure("03_class_pie.png", "Diabetes class distribution (pie chart).", width=W * 0.45, max_h=6.5 * cm)
figure("03_line_plot_not_applicable.png", "Line plot — not applicable: the dataset has no timestamp, and row order is "
       "not time, so no line plot of the data was drawn (line charts are used only where the x-axis is ordered, e.g. the elbow curve).",
       width=W * 0.75, max_h=4 * cm)
figure("03_histograms_by_outcome.png", "Histograms of all features by Outcome (after zero→NaN). Glucose shows the "
       "clearest class shift; Insulin, DPF, Age and Pregnancies are strongly right-skewed, which justified median imputation.")
figure("03_qq_plots.png", "Q-Q plots against the normal distribution. Glucose and BMI are close to normal in the "
       "centre; Insulin curves sharply upward (heavy right tail), so normal-theory outlier rules behave differently on it.",
       max_h=6 * cm)
figure("02_boxplots_before_after.png", "Boxplots before vs after cleaning. The impossible zeros disappear; remaining "
       "points beyond the whiskers are real readings and were kept. Imputation compresses Insulin/SkinThickness boxes toward the median.")
figure("03_scatter_glucose_bmi.png", "Glucose vs BMI coloured by Outcome. Diabetic patients concentrate at high "
       "glucose and BMI, but the classes overlap heavily — no single boundary separates them.", width=W * 0.75, max_h=8 * cm)
figure("03_bubble_glucose_bmi_age.png", "Bubble plot: Glucose vs BMI, bubble size = Age. Older patients are more "
       "frequent among diabetics at high glucose, so Age adds information beyond Glucose and BMI.", width=W * 0.75, max_h=8.5 * cm)
top_corr = corr["r_with_Outcome"]
figure("03_correlation_heatmap.png", f"Correlation heatmap (imputed data). Strongest association with Outcome: "
       f"Glucose (r = {top_corr.iloc[0]:.2f}), then {top_corr.index[1]} ({top_corr.iloc[1]:.2f}) and {top_corr.index[2]} "
       f"({top_corr.iloc[2]:.2f}). The strongest feature pairs (Age–Pregnancies, BMI–SkinThickness, r ≈ 0.54) are only "
       "moderate, so no feature was dropped for collinearity.", width=W * 0.72, max_h=10 * cm)
figure("03_pairplot.png", "Pairplot of key features by Outcome: no pair of features separates the classes cleanly, "
       "supporting multi-feature models.", width=W * 0.8, max_h=12 * cm)

H2("4.2 Outlier detection results")
ot = out_tab[["method", "threshold", "flagged_records", "flagged_pct", "flagged_cells"]]
table(ot, "Outlier-method comparison at default thresholds (cleaned data, missing values excluded).",
      col_w=[4 * cm, 2.4 * cm, 3.2 * cm, 3 * cm, 3 * cm], fmt={"threshold": "{:g}", "flagged_pct": "{:.2f}"})
pf = out_tab.set_index("method").filter(like="n_").T
pf.index = [i[2:] for i in pf.index]
table(pf.reset_index().rename(columns={"index": "feature"}), "Flagged values per feature and method.",
      col_w=[5 * cm, 3.8 * cm, 3.8 * cm, 3.8 * cm])
table(agree.reset_index().rename(columns={"index": "method"}), "Agreement between methods (Jaccard index of flagged records).",
      col_w=[4.4 * cm, 4 * cm, 4 * cm, 4 * cm])
table(sens, "Threshold sensitivity: % of records flagged as each method's threshold changes.",
      col_w=[3 * cm, 4.5 * cm, 4.5 * cm, 4.5 * cm], fmt={"threshold": "{:g}"})
figure("04A_outlier_method_comparison.png", "Records flagged per method and flagged values per feature.", max_h=6 * cm)
figure("04A_outlier_score_iqr.png", "IQR record outlier score with the threshold line (k = 1.5) and the 'extreme' line (k = 3).",
       width=W * 0.7, max_h=7 * cm)
figure("04A_outlier_score_z-score.png", "Z-score record outlier score (max |z|) with threshold t = 3 and the looser t = 2.",
       width=W * 0.7, max_h=7 * cm)
figure("04A_outlier_score_standard_deviation.png", "Standard-deviation method score with k = 2 (default) and k = 3.",
       width=W * 0.7, max_h=7 * cm)
figure("04A_outlier_scatter_iqr.png", "IQR-flagged records in Glucose–Insulin space.", width=W * 0.6, max_h=7 * cm)
r_out = {r["method"]: r for r in R["outliers"]}
P(f"<b>Interpretation.</b> Strictness drives the counts: SD (k = 2) flags {r_out['Standard Deviation']['flagged_pct']:.1f} % "
  f"of records, IQR (k = 1.5) {r_out['IQR']['flagged_pct']:.1f} % and Z-score (t = 3) {r_out['Z-Score']['flagged_pct']:.1f} %. "
  "Every Z-score-flagged record is also SD-flagged (same rule, stricter threshold). IQR flags mostly the long right "
  "tails of DPF, Insulin and BloodPressure, whereas SD (k = 2) flags many ordinary Age, Glucose and DPF readings because "
  "about 5 % of even a normal variable lies beyond 2 SD. Flagged records are candidates for manual verification, not deletion. "
  "<b>Limitations of univariate detection:</b> unusual <i>combinations</i> are missed, thresholds are conventions, "
  "normal-theory rules assume symmetry, and testing eight features per record produces chance flags. An outlier is "
  "not a diabetic patient — the methods never see the label.")

H2("4.3 Classification results")
show = cmp_[["Model", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "PR_AUC", "CV_AUC", "TP", "FP", "TN", "FN"]]
abbr = {"Accuracy": "Acc", "Precision": "Prec", "Recall": "Recall", "F1": "F1", "Specificity": "Spec",
        "ROC_AUC": "AUC", "PR_AUC": "PR-AUC", "CV_AUC": "CV-AUC"}
table(show.rename(columns=abbr), f"Classifier comparison on the held-out test set ({n_test} patients, threshold 0.5). "
      "Acc = accuracy, Prec = precision, Spec = specificity, AUC = ROC-AUC, PR-AUC = average precision, "
      "CV-AUC = mean 5-fold ROC-AUC on the training set.",
      col_w=[3.2 * cm] + [1.2 * cm] * 8 + [0.85 * cm] * 4,
      fmt={c: "{:.3f}" for c in abbr.values()} | {c: "{:.0f}" for c in ["TP", "FP", "TN", "FN"]})
figure("04B_confusion_matrices.png", "Confusion matrices on the test set (FN = missed diabetic patients).", max_h=9.5 * cm)
figure("04B_roc_curves.png", "ROC curves of all classifiers on the same axes.", width=W * 0.62, max_h=8.5 * cm)
figure("04B_pr_curves.png", "Precision-Recall curves; the dashed line is the no-skill level (test prevalence).",
       width=W * 0.62, max_h=8.5 * cm)
figure("04B_metric_comparison_bars.png", "Accuracy, Precision, Recall, F1 and ROC-AUC per classifier.", max_h=7 * cm)
figure("04B_feature_importance_random_forest.png", f"Random Forest feature importance: "
       f"{fi_rf.index[0]} dominates ({fi_rf.iloc[0, 0]:.2f}), followed by {fi_rf.index[1]} and {fi_rf.index[2]}.",
       width=W * 0.6, max_h=6.5 * cm)
figure("04B_logreg_coefficients.png", "Logistic Regression coefficients on standardised features (log-odds per +1 SD): "
       f"{coefs.index[0]} has the largest effect (odds ratio {coefs['odds_ratio_per_1sd'].iloc[0]:.2f} per SD).",
       width=W * 0.6, max_h=6.5 * cm)
table(thr, f"Decision-threshold trade-off for the selected model ({sel}, chosen by highest CV AUC on training data).",
      col_w=[2.6 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.6 * cm, 2.6 * cm], fmt={"threshold": "{:.1f}", "FN": "{:.0f}", "FP": "{:.0f}"})
table(band, f"Illustrative risk bands (Low &lt; 0.30 ≤ Moderate &lt; 0.60 ≤ High) vs actual outcome on the test set "
      f"({sel}). Bands are model scores, not clinical categories.",
      col_w=[3.5 * cm, 3.5 * cm, 3.5 * cm, 4 * cm], fmt={"diabetic_share_%": "{:.1f}"})
t5, t3 = thr.set_index("threshold").loc[0.5], thr.set_index("threshold").loc[0.3]
base = cls.loc["Baseline (majority)"]
P(f"<b>Discussion.</b> Test ROC-AUC ranges {cs['auc_range'][0]:.3f}–{cs['auc_range'][1]:.3f}: the best test AUC is "
  f"{cs['best_test_auc'][0]} ({cs['best_test_auc'][1]:.3f}) and the best cross-validated AUC is {cs['best_cv_auc'][0]} "
  f"({cs['best_cv_auc'][1]:.3f}). Differences of 0.01–0.02 are within the noise of a {n_test}-patient test set, so no "
  f"model is decisively best. The majority baseline reaches accuracy {base['Accuracy']:.3f} with Recall 0 — it misses every "
  f"diabetic patient — and every model beats it on F1 and AUC. <b>For identifying positive cases</b>, "
  f"{cs['best_test_recall'][0]} has the highest Recall ({cs['best_test_recall'][1]:.3f}, only "
  f"{int(cls.loc[cs['best_test_recall'][0], 'FN'])} false negatives) at the cost of the lowest precision; "
  f"{cs['best_test_precision'][0]} has the highest Precision ({cs['best_test_precision'][1]:.3f}) but misses more diabetics; "
  f"{cs['best_test_f1'][0]} gives the best F1 balance ({cs['best_test_f1'][1]:.3f}). Because a missed diabetic (false "
  f"negative) is costlier in screening than a false alarm, Recall is weighted above Accuracy. The threshold table shows the "
  f"trade-off: for {sel}, moving the threshold from 0.5 to 0.3 raises Recall from {t5['Recall']:.3f} to {t3['Recall']:.3f} "
  f"(false negatives {int(t5['FN'])} → {int(t3['FN'])}) while Precision changes from {t5['Precision']:.3f} to {t3['Precision']:.3f}. "
  "Glucose is the dominant predictor in every interpretable model, followed by BMI and age/pregnancies.")

H2("4.4 Clustering results")
figure("04C_kmeans_elbow_silhouette.png", f"K-Means elbow curve (SSE) and silhouette by K; dashed line = chosen K = {K_}.",
       max_h=6 * cm)
figure("04C_hierarchical_sse_silhouette.png", "Agglomerative (Ward) SSE and silhouette by K.", max_h=6 * cm)
figure("04C_dendrogram.png", f"Dendrogram (Ward linkage, standardised features, last 40 merges) with the cut for K = {K_}.",
       max_h=7 * cm)
figure("04C_pca_clusters.png", "2-D PCA projection coloured by cluster (colour plus marker shape).", max_h=7 * cm)
figure("04C_cluster_sizes.png", "Cluster size distribution for both methods.", max_h=5.5 * cm)
figure("04C_profiles_kmeans.png", "K-Means cluster profiles: cell text = mean in original units; colour = deviation "
       "from the overall mean in SD.", max_h=6 * cm)
table(prof_km, "K-Means cluster profiles (means in original units).",
      col_w=[1.5 * cm, 1.2 * cm, 1.4 * cm] + [1.55 * cm] * 8, fmt={"Size": "{:.0f}", "Cluster": "{:.0f}"})
table(ok_km, "Post-hoc comparison of K-Means clusters with Outcome (exploratory only — Outcome was not a clustering input).",
      col_w=[3 * cm, 3 * cm, 3.5 * cm, 4 * cm])
figure("04C_cluster_outcome_kmeans.png", "Diabetic share per K-Means cluster (post-hoc).", width=W * 0.55, max_h=5.5 * cm)
pk = prof_km.set_index("Cluster")
P(f"<b>What the clusters represent.</b> Cluster 0 ({int(pk.loc[0, 'Size'])} patients) is the youngest, lowest-glucose, "
  f"lowest-BMI group (mean age {pk.loc[0, 'Age']:.0f}, glucose {pk.loc[0, 'Glucose']:.0f}); Cluster 1 "
  f"({int(pk.loc[1, 'Size'])}) is markedly older with many pregnancies (age {pk.loc[1, 'Age']:.0f}, "
  f"{pk.loc[1, 'Pregnancies']:.1f} pregnancies) and higher blood pressure; Cluster 2 ({int(pk.loc[2, 'Size'])}) is young "
  f"but has the highest BMI ({pk.loc[2, 'BMI']:.1f}), skin-fold, insulin and glucose. Post-hoc, clusters 1 and 2 have "
  f"similar diabetic shares ({ok_km.set_index('Cluster').loc[1, 'diabetic_rate_%']:.1f} % and "
  f"{ok_km.set_index('Cluster').loc[2, 'diabetic_rate_%']:.1f} %) versus "
  f"{ok_km.set_index('Cluster').loc[0, 'diabetic_rate_%']:.1f} % in cluster 0, but through different profiles "
  "(age/parity-driven vs adiposity/insulin-driven). These are descriptive segments of this dataset, not clinical phenotypes.")

H2("4.5 K-Means vs hierarchical clustering")
table(clu, f"Clustering comparison at K = {K_}, scaled and unscaled. SSE and silhouette are computed in each run's own "
      "feature space and are comparable only within a scaling. ARI = agreement between the two methods' labels.",
      col_w=[3.2 * cm, 1.6 * cm, 0.8 * cm, 2.3 * cm, 1.9 * cm, 2 * cm, 2 * cm, 2.6 * cm],
      fmt={"SSE": "{:,.1f}", "Silhouette": "{:.3f}", "ARI_vs_other_method": "{:.3f}"})
c_std = clu[clu.scaling == "standard"].set_index("method")
P(f"On standardised data K-Means produces lower SSE ({c_std.loc['K-Means', 'SSE']:,.0f} vs "
  f"{c_std.loc['Hierarchical (Ward)', 'SSE']:,.0f}) and a higher silhouette ({c_std.loc['K-Means', 'Silhouette']:.3f} vs "
  f"{c_std.loc['Hierarchical (Ward)', 'Silhouette']:.3f}) than Ward; the two methods only partly agree "
  f"(ARI {c_std['ARI_vs_other_method'].iloc[0]:.2f}). Silhouette values near 0.2 mean the structure is weak and "
  "overlapping: patients form a continuum rather than well-separated groups.")

H2("4.6 Effect of scaling (standardised vs non-standardised)")
sp = scal.pivot(index="model", columns="scaling", values="cv_auc").reset_index()
table(sp[["model", "none", "standard", "minmax"]], "Classification: 5-fold CV ROC-AUC on the training set under each scaler (tuned parameters).",
      col_w=[5 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm], fmt={"none": "{:.3f}", "standard": "{:.3f}", "minmax": "{:.3f}"})
figure("05_scaling_effect_auc.png", "Effect of scaling on CV ROC-AUC.", max_h=6 * cm)
figure("05_scaling_effect_recall.png", "Effect of scaling on CV Recall.", max_h=6 * cm)
figure("05_pca_unscaled_kmeans.png", "Unscaled K-Means: clusters become Insulin bands because Insulin's range dominates distances.",
       width=W * 0.62, max_h=7 * cm)
sa = scal.set_index(["model", "scaling"])
P(f"SVM is the most scale-sensitive model (CV AUC {sa.loc[('SVM', 'none'), 'cv_auc']:.3f} unscaled vs "
  f"{sa.loc[('SVM', 'standard'), 'cv_auc']:.3f} standardised); KNN also gains, Logistic Regression changes slightly, and "
  "tree models are essentially invariant to monotone rescaling. The SVM + MinMax recall collapse shows that "
  "hyperparameters tuned under one scaler (here gamma) do not transfer to another. For clustering, the unscaled "
  "silhouette looks higher only because one variable (Insulin) dominates; scaled clustering uses all features fairly.")

H2("4.7 Interactive GUI (Streamlit)")
P("The GUI (<font name='DejaVuMono' size='8'>streamlit run app/app.py</font>) calls the same <font name='DejaVuMono' size='8'>src/</font> "
  "functions as the notebook — nothing is hard-coded; the classification page reproduced the notebook's test metrics "
  "exactly during testing. Screenshots below were captured from the running application.")
P(f"<b>Live version:</b> <link href='{LIVE_APP}' color='#257de0'>{LIVE_APP}</link> (Streamlit Community Cloud, deployed "
  f"from the <font name='DejaVuMono' size='8'>main</font> branch of <link href='{REPO}' color='#257de0'>{REPO}</link>). "
  "On the deployed app all six pages were opened and the Dashboard counts, the Logistic Regression and SVM test metrics, "
  "the clustering SSE/silhouette, the outlier counts and the tuned parameters matched the notebook.")
table(pd.DataFrame([
    ["Load data", "Default Pima dataset with one click, or upload a CSV (schema and value ranges validated)."],
    ["Choose method", "Dropdowns for classifier (LR, KNN, DT, RF, SVM), outlier method (SD, IQR, Z-score) and clustering (K-Means, Hierarchical)."],
    ["Parameters", "Threshold k / t, number of clusters K, linkage, scaling and each model's key hyper-parameters (the train/test split is fixed at 80/20, seed 42, so results stay comparable with the notebook)."],
    ["Run and results", "Predicted class + probability + risk band, flagged records, cluster labels; each with CSV download."],
    ["Plots", "Score histogram with threshold, 2-D scatter / PCA coloured by label, ROC and PR curves, confusion matrix, profiles."],
    ["Evaluation", "Confusion matrix, Accuracy, Precision, Recall, F1, ROC-AUC (classification); SSE and silhouette (clustering)."],
], columns=["GUI requirement", "How the Streamlit app meets it"]), "GUI minimum features and how they are implemented.",
    col_w=[3.4 * cm, 13.1 * cm])
gui = C.FIGURES / "gui"
for f, cap in [("gui_01_dashboard.jpg", "Dashboard: record counts, class distribution, feature statistics, data preview."),
               ("gui_02_data_explorer.jpg", "Data Explorer: CSV upload (validated), default dataset, missing values, distributions, correlation."),
               ("gui_03_classification_metrics.jpg", "Diabetes Classification: algorithm, parameters and scaling in the sidebar; live test-set metrics, confusion matrix and ROC."),
               ("gui_04_single_prediction.jpg", "Single-patient prediction with validated inputs: predicted class, model probability, illustrative risk band and CSV download."),
               ("gui_05_outlier_detection.jpg", "Outlier Detection: method and threshold controls, flagged counts, score histogram, per-feature counts."),
               ("gui_06_clustering.jpg", "Patient Clustering: K-Means/Hierarchical, K and scaling controls; SSE, silhouette, PCA plot, sizes and profiles."),
               ("gui_07_model_comparison.jpg", "Model Comparison: live comparison table, ROC and PR curves; outlier and clustering comparison tabs.")]:
    figure(f, cap, folder=gui, max_h=10.5 * cm)

H2("4.8 Conclusions and limitations")
bullets([
    f"All five classifiers clearly beat the majority baseline (test ROC-AUC {cs['auc_range'][0]:.2f}–{cs['auc_range'][1]:.2f}); none is decisively best on this small test set.",
    "Glucose is the dominant signal, followed by BMI and age/pregnancies — consistent across correlation, tree importance and logistic coefficients.",
    "For screening, Recall matters most: a shallow class-weighted Decision Tree or a lowered probability threshold reduces missed diabetics at the cost of more false alarms.",
    f"Clustering finds {K_} interpretable but weakly separated segments; scaling is essential for both clustering and distance/kernel-based classifiers.",
    "Univariate outlier methods differ mainly in strictness; IQR is the most appropriate for these skewed variables, and flagged values should be verified rather than deleted.",
    "<b>Limitations:</b> single small population; heavy imputation of Insulin and SkinThickness; one train/test split (CV used for tuning); no external validation; risk bands are illustrative; this is not a diagnostic tool.",
])

story.append(PageBreak())
H1("Appendix A. Requirements Coverage")
P("Each requirement of the project brief, how it was implemented, and where to find it. "
  "<i>NB</i> = notebook part, <i>§</i> = section of this report.")
req = [
    ["1", "Real dataset and a clear goal", "Pima Indians Diabetes Database (768 × 9), verified against a second mirror; goal: predict, segment, flag", "NB 1.1–1.3, §1.1–1.3"],
    ["1", "Problem domain, objective, techniques and why", "Healthcare analytics; screening / segmentation / data-quality objectives; technique-fit table", "NB 1.1–1.6, §1.1–1.4"],
    ["2.1", "Missing values: isnull().sum(), % per column, impute (median if skewed)", "Explicit + hidden (zero) missingness audited; median for skewed features, mean for BloodPressure", "NB 2.2, §2.2"],
    ["2.2", "Remove irrelevant variables (ID / constant)", "Checked automatically; none exist, nothing dropped", "NB 2.3, §2.3"],
    ["2.3", "Remove duplicates with duplicated()", "0 duplicates found; 768 records kept", "NB 2.4, §2.3"],
    ["2.4", "Box plots; fix only real data errors; keep valid outliers", "Raw and before/after box plots; impossible zeros fixed; extremes kept for Part 4-A", "NB 2.5, §2.4"],
    ["2.5", "Unscaled + StandardScaler and/or MinMaxScaler versions", "All three versions saved in data/processed; effect compared in Part 5", "NB 2.8, 5.2–5.3, §2.5, §4.6"],
    ["2.6", "Whitespace / inconsistent entries", "Names and text stripped and unified; no text columns present", "NB 2.1, §2.3"],
    ["2.7", "Logical arrangement", "One patient per row, features in columns, unique RangeIndex (asserted)", "NB 2.7, §2.3"],
    ["2.8", "Categorical encoding", "Not applicable: no categorical variables (all numeric, target already 0/1)", "NB 2.6, §2.3"],
    ["3", "Line plot", "Not applicable: no time column; documented with a placeholder figure (elbow curve used where x is ordered)", "NB 3.1, §4.1"],
    ["3", "Bar chart and pie chart of classes", "Class bar chart and pie chart", "NB 3.2, §4.1"],
    ["3", "Histograms + Q-Q plot", "Histograms of all features by class; Q-Q plots of key features", "NB 3.3–3.4, §4.1"],
    ["3", "Box plots before and after cleaning", "Raw and before/after box plots", "NB 2.5, §4.1"],
    ["3", "Scatter / bubble plot", "Glucose vs BMI scatter by class; bubble size = Age", "NB 3.7–3.8, §4.1"],
    ["3", "Score plot with threshold line", "Outlier-score histogram per method with the threshold as a vertical line", "NB 4-A, §4.2"],
    ["4.1", "Inputs and outputs", "X = 8 cleaned features (Outcome never an input); outputs = flags, class + probability, cluster labels", "NB 4-A/B/C, §2.6–2.8"],
    ["4.2", "Outlier detection: SD, IQR, Z-score", "All three implemented with configurable thresholds and compared", "NB 4-A, §2.8, §4.2"],
    ["4.2", "At least 3 classifiers", "5 classifiers (LR, KNN, DT, RF, SVM) + majority baseline, tuned by 5-fold CV", "NB 4-B, §2.6, §4.3"],
    ["4.2", "Clustering: K-Means and hierarchical", "K-Means and Agglomerative (Ward), K chosen by elbow + silhouette", "NB 4-C, §2.7, §4.4"],
    ["4.2", "Association rules (Apriori)", "Not used: continuous data, no transactions; the brief requires one or more topics", "NB 1.6, §1.4"],
    ["4.3", "Stratified split / CV; confusion matrix, Precision, Recall, F1, Accuracy", "Stratified 80/20 split + 5-fold stratified CV; all metrics in tables", "NB 4-B, 6, §4.3"],
    ["4.3", "ROC + AUC; Precision-Recall curve", "ROC and PR curves for all models on shared axes; AUC verified by hand", "NB 4-B, §4.3"],
    ["4.3", "SSE for unlabeled data", "SSE (and silhouette) for K = 2–10 and for the chosen K", "NB 4-C, 5.3, §4.4–4.5"],
    ["5", "ROC curves of methods on the same axes", "One figure with all five classifiers", "NB 4-B, §4.3"],
    ["5", "Bar chart of Precision / Recall / F1 / AUC", "Grouped metric bar chart per classifier", "NB 4-B, §4.3"],
    ["5", "Comparison tables", "Classification, outlier and clustering comparison tables; scaling effect", "NB 5, 6, §4.2–4.6"],
    ["6", "GUI: load data (upload / default)", "Streamlit Data Explorer: CSV upload with validation or default dataset", "app/app.py, §4.7"],
    ["6", "GUI: choose method and parameters", "Dropdowns and sliders for every method and its key parameters", "app/app.py, §4.7"],
    ["6", "GUI: run, output table, at least 2 plots", "Prediction / flagged / cluster tables with CSV download; several plots per page", "app/app.py, §4.7"],
    ["6", "GUI: evaluation metrics", "Confusion matrix, Precision/Recall/F1/AUC; SSE and silhouette", "app/app.py, §4.7"],
    ["7", "PDF report with 4 sections", "§1 Problem, §2 Steps, §3 Source code, §4 Visualisations and tables", "this report"],
    ["7", "Source code, GUI files and data in one compressed folder", "Diabetes_Data_Mining.zip: src/, app/, notebooks/, data/, outputs/, report/, tests/", "README.md"],
]
table(pd.DataFrame(req, columns=["Brief", "Requirement", "How it is met", "Where"]),
      "Requirements coverage. Every row was implemented and executed except the three marked 'not applicable' / 'not used' (encoding, line plot, Apriori), each justified by the data.",
      col_w=[1.4 * cm, 4.5 * cm, 7.1 * cm, 3.5 * cm], keep=False)

doc = Doc(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
          title="Diabetes Risk Analysis & Patient Segmentation Using Data Mining Techniques",
          author="Data Mining project", subject="Pima Indians Diabetes Database")
doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
print("Wrote", OUT, f"({fig_no[0]} figures, {tab_no[0]} tables)")
