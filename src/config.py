"""Project-wide constants: paths, column names, seeds and plot palette.

Keeping these in one place means the notebook, the Streamlit app and the
report builder all agree on the same feature list, seed and folders.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
MODELS = OUTPUTS / "models"
REPORT_DIR = PROJECT_ROOT / "report"

RAW_CSV = DATA_RAW / "diabetes.csv"

DATASET_SOURCES = {
    "Kaggle (UCI ML)": "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
    "CSV with headers (used)": "https://raw.githubusercontent.com/Zue77/Pima-Indians-Diabetes-Dataset/main/diabetes.csv",
    "Raw CSV, no header (cross-check)": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
}

# ---------------------------------------------------------------- columns
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"
CLASS_NAMES = {0: "Non-Diabetic", 1: "Diabetic"}

# Zero is physiologically impossible for these measurements, so a 0 is a
# missing/unrecorded value.  Pregnancies is NOT in this list: 0 is valid.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_DESCRIPTIONS = {
    "Pregnancies": "Number of times pregnant (count)",
    "Glucose": "Plasma glucose concentration, 2 h oral glucose tolerance test (mg/dL)",
    "BloodPressure": "Diastolic blood pressure (mm Hg)",
    "SkinThickness": "Triceps skin-fold thickness (mm)",
    "Insulin": "2-hour serum insulin (mu U/mL)",
    "BMI": "Body mass index (kg/m^2)",
    "DiabetesPedigreeFunction": "Diabetes pedigree function (family-history score, unitless)",
    "Age": "Age (years)",
    "Outcome": "Class label: 1 = diabetes within 5 years (diagnosed), 0 = not",
}

# Broad plausibility limits used ONLY to flag impossible values.  They are
# deliberately wide (not clinical reference ranges): values inside them are
# kept even when unusual.
PLAUSIBLE_RANGES = {
    "Pregnancies": (0, 20),
    "Glucose": (20, 600),
    "BloodPressure": (20, 180),
    "SkinThickness": (2, 120),
    "Insulin": (2, 1200),
    "BMI": (10, 80),
    "DiabetesPedigreeFunction": (0.0, 3.0),
    "Age": (18, 110),
}

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Illustrative model-score bands.  NOT clinical categories.
RISK_BANDS = [(0.0, 0.30, "Low"), (0.30, 0.60, "Moderate"), (0.60, 1.0001, "High")]

# ---------------------------------------------------------------- palette
# Validated categorical slots (dataviz reference palette, light mode).
COLOR_NEG = "#257de0"   # Non-diabetic  (blue)
COLOR_POS = "#f47230"   # Diabetic      (orange)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = ["#1757ac", "#efefef", "#ec4647"]   # blue <-> gray <-> red
SEQUENTIAL = "Blues"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, MODELS, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
