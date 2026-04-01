"""
config.py  —  all constants, paths, and mappings used across the project.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATA_RAW   = ROOT / "data" / "raw"
DATA_PROC  = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

TRAIN_CSV = DATA_RAW / "train.csv"
TEST_CSV  = DATA_RAW / "test.csv"

MODEL_PATH   = MODELS_DIR / "gbc_model.pkl"
SCALER_PATH  = MODELS_DIR / "scaler.pkl"
COLUMNS_PATH = MODELS_DIR / "train_columns.pkl"
XAI_MODEL_PATH = MODELS_DIR / "xai_explainer_model.pkl"
XAI_MODEL_META_PATH = MODELS_DIR / "xai_model_metrics.json"

# ── Columns to drop  (notebook cell 6) ────────────────────────────────────────
DROP_COLS = [
    "Patient Id", "Family Name", "Patient First Name", "Father's name",
    "Institute Name", "Location of Institute", "Place of birth",
    "Parental consent", "Follow-up",
]

# ── Categorical cols for OHE — Section 2 (with Genetic Disorder) ──────────────
# Mirrors notebook cell 62
CAT_COLS = [
    "Genes in mother's side", "Inherited from father", "Maternal gene",
    "Paternal gene", "Genetic Disorder",
    "Respiratory Rate (breaths/min)", "Heart Rate (rates/min",
    "Birth asphyxia", "Autopsy shows birth defect (if applicable)",
    "Folic acid details (peri-conceptional)", "H/O serious maternal illness",
    "H/O radiation exposure (x-ray)", "H/O substance abuse",
    "Assisted conception IVF/ART", "History of anomalies in previous pregnancies",
    "Birth defects", "Blood test result", "Status", "Gender",
]

# ── Columns scaled with MinMaxScaler (notebook cell 69) ───────────────────────
SCALE_COLS = [
    "Blood cell count (mcL)",
    "White Blood cell count (thousand per microliter)",
    "No. of previous abortion",
]

# ── Test-set fillna values (notebook cell 13) ─────────────────────────────────
TEST_FILLNA = {
    "Patient Age": 4.0,
    "Genes in mother's side": "Yes",
    "Inherited from father": "No",
    "Maternal gene": "Yes",
    "Paternal gene": "No",
    "Blood cell count (mcL)": 4.898916949522597,
    "Mother's age": "23.0",
    "Father's age": "20.0",
    "Respiratory Rate (breaths/min)": "Normal (30-60)",
    "Heart Rate (rates/min": "Normal",
    "Test 1": 0.0, "Test 2": 0.0, "Test 3": 0.0,
    "Test 4": 1.0, "Test 5": 0.0,
    "Gender": "Ambiguous",
    "Birth asphyxia": "Yes",
    "Autopsy shows birth defect (if applicable)": "Not applicable",
    "Folic acid details (peri-conceptional)": "Yes",
    "H/O serious maternal illness": "No",
    "H/O radiation exposure (x-ray)": "Not applicable",
    "H/O substance abuse": "-",
    "Assisted conception IVF/ART": "Yes",
    "History of anomalies in previous pregnancies": "Yes",
    "No. of previous abortion": 2.0,
    "Birth defects": "Singular",
    "White Blood cell count (thousand per microliter)": "7.486223987209439",
    "Blood test result": "slightly abnormal",
    "Symptom 1": 1.0, "Symptom 2": 1.0, "Symptom 3": 1.0,
    "Symptom 4": 0.0, "Symptom 5": 0.0,
}

# ── Label encoding  (notebook cells 27 / 60) ──────────────────────────────────
SUBCLASS_TO_INT = {
    "Cystic fibrosis": 0,
    "Leber's hereditary optic neuropathy": 1,
    "Diabetes": 2,
    "Leigh syndrome": 3,
    "Cancer": 4,
    "Tay-Sachs": 5,
    "Hemochromatosis": 6,
    "Mitochondrial myopathy": 7,
    "Alzheimer's": 8,
}
INT_TO_SUBCLASS = {v: k for k, v in SUBCLASS_TO_INT.items()}

# Subclass → parent disorder  (notebook cell 10 — derived from groupby)
SUBCLASS_TO_DISORDER = {
    "Leber's hereditary optic neuropathy": "Mitochondrial genetic inheritance disorders",
    "Leigh syndrome":                       "Mitochondrial genetic inheritance disorders",
    "Mitochondrial myopathy":               "Mitochondrial genetic inheritance disorders",
    "Cancer":                               "Multifactorial genetic inheritance disorders",
    "Diabetes":                             "Multifactorial genetic inheritance disorders",
    "Alzheimer's":                          "Multifactorial genetic inheritance disorders",
    "Cystic fibrosis":                      "Single-gene inheritance diseases",
    "Tay-Sachs":                            "Single-gene inheritance diseases",
    "Hemochromatosis":                      "Single-gene inheritance diseases",
}

# ── Best GBC hyperparameters  (notebook cells 47-51) ──────────────────────────
GBC_PARAMS = dict(
    learning_rate=0.01,
    n_estimators=1500,
    max_depth=4,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=1,
    max_features="sqrt",
    random_state=10,
    verbose=1,
)
