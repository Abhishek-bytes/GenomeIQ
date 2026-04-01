# Genetic Disorder Predictor

A Streamlit web app that predicts genetic disorder subclasses from patient
clinical and genomic data, explains each prediction using **SHAP** and **LIME**,
and provides clinical recommendations for every subclass.

---

## Project structure

```
genetic_disorder_predictor/
│
├── app.py                    ← Streamlit entry point (run this)
├── train.py                  ← Offline training script (run once)
├── requirements.txt
├── README.md
│
├── data/
│   └── raw/
│       ├── train.csv         ← Kaggle training set (22 083 rows)
│       └── test.csv          ← Kaggle test set   (9 465 rows)
│
├── models/                   ← Created by train.py
│   ├── gbc_model.pkl         ← Trained GradientBoostingClassifier
│   ├── xai_explainer_model.pkl ← XGBoost/RandomForest model for SHAP+LIME
│   ├── scaler.pkl            ← Fitted MinMaxScaler
│   ├── train_columns.pkl     ← Feature column list (inference alignment)
│   └── metrics.json          ← Val / test accuracy
│
├── src/
│   ├── config.py             ← Paths, constants, label maps
│   ├── preprocessing.py      ← Full preprocessing pipeline (notebook-faithful)
│   ├── model.py              ← Train / save / load / predict
│   ├── explainer.py          ← SHAP + LIME wrappers
│   └── recommendations.py   ← Clinical guidelines per subclass
│
├── pages/
│   ├── 01_home.py            ← Patient input form
│   ├── 02_results.py         ← Prediction + probability chart + recommendations
│   ├── 03_explain.py         ← SHAP waterfall / bar + LIME explanation
│   └── 04_about.py           ← Methodology, paper refs, dataset info
│
├── notebooks/
│   ├── Of_Genomes_and_Genetics_with_XAI.ipynb
│   │   Original 114 cells + 30 new XAI cells (SHAP + LIME)
│   └── XAI_SHAP_LIME_Training.ipynb
│       Trains dedicated XAI model (XGBoost → RandomForest fallback)
│
├── assets/
│   └── style.css
└── .streamlit/
    └── config.toml
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Dataset — already included

`train.csv` and `test.csv` are in `data/raw/`. No download needed.

### 3. Train the model

```bash
python train.py
```

Expected output:
```
Val acc : 0.7309
Test acc: 0.7175
```

Artifacts saved to `models/` (~32 MB total).

Training now also exports a dedicated SHAP/LIME explainer model at `models/xai_explainer_model.pkl` while keeping the original GradientBoosting predictor for app predictions.

> **Skip this step** if the `models/` folder already contains the `.pkl` files —
> they are pre-trained and included in this zip.

### 4. Launch the app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## App pages

| Page | What it does |
|---|---|
| **Predict** | Fill in patient demographics, genes, clinical values, tests, and symptoms |
| **Results** | View predicted disorder + subclass, confidence score, probability chart, and tabbed clinical recommendations |
| **Explanation** | SHAP waterfall / bar chart + LIME feature-condition weights for the prediction |
| **About** | Methodology, paper citations, dataset info, disclaimer |

---

## Preprocessing pipeline

Mirrors the notebook exactly:

| Step | Notebook cells | Code |
|---|---|---|
| Drop identifier columns | 6 | `drop_columns()` |
| Fill train NaN (group-wise + global) | 10 | `fill_train_missing()` |
| Fill test NaN (fixed fill dict) | 13 | `fill_test_missing()` |
| Encode target (Disorder Subclass → 0-8) | 27, 60 | `encode_target()` |
| One-hot encode 19 categorical cols incl. Genetic Disorder | 62 | `one_hot_encode()` |
| Cast to float64 | 63 | `to_float()` |
| Engineer aggregate features | 65 | `add_aggregate_features()` |
| MinMaxScaler (blood cell, WBC, abortions) | 69 | `scale_columns()` |

---

## Model

**GradientBoostingClassifier** — best model from grid-search in the notebook
(cells 47–51, Section 2 with Genetic Disorder as a feature):

```python
GradientBoostingClassifier(
    learning_rate=0.01,
    n_estimators=1500,
    max_depth=4,
    max_features='sqrt',
    random_state=10,
)
```

---

## XAI — SHAP and LIME

### SHAP
- `shap.TreeExplainer` — exact, fast for gradient-boosted trees
- Decomposes prediction into per-feature Shapley contributions (sum = model output)
- Waterfall plot, bar chart, summary beeswarm, force plot, dependence plot

### LIME
- `LimeTabularExplainer` — local linear surrogate (~1000 neighbourhood samples)
- Returns if-then condition weights (e.g. *"Blood cell count ≤ 4.8 → +0.12"*)

---

## Research papers

| # | Paper | Key contribution |
|---|---|---|
| 1 | Guidotti et al., 2018 — *A Survey of Methods for Explaining Black Box Models* | XAI taxonomy; outcome explanation definition (Def. 2); LIME classified as agnostic explanator (§ 7.2) |
| 2 | Raza et al., 2023 — *Predicting Genetic Disorder Using Chain Classifier Approach* | Dataset, preprocessing pipeline, ETRF features, model benchmark |
| 3 | Samek et al., 2017 — *Explainable AI: Understanding Deep Learning Models* | Decomposition (SHAP) > sensitivity analysis (SA) — motivates SHAP choice |
| 4 | Hanassab et al., 2025 — *XAI to Identify Follicles (Nature Communications)* | Clinical XAI; SHAP beeswarm for feature attribution (Fig. 3b) |

---

## Disclaimer

This tool is for **research and educational purposes only**. It is **not** a
certified medical device. All clinical decisions must be made by a qualified
healthcare professional.
