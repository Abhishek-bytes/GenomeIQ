"""
pages/04_about.py — methodology, paper references, dataset info, disclaimer.
"""
import json
from pathlib import Path
import streamlit as st

st.title("📖 About This Application")
st.markdown(
    "This app predicts the **genetic disorder subclass** from patient "
    "clinical and genomic features, then explains the prediction using "
    "SHAP and LIME, and provides clinical recommendations."
)

# Try to load saved metrics
metrics_path = Path(__file__).parent.parent / "models" / "metrics.json"
if metrics_path.exists():
    m = json.loads(metrics_path.read_text())
    st.info(
        f"**Model performance** — Validation accuracy: **{m['val_accuracy']:.1%}** · "
        f"Test accuracy: **{m['test_accuracy']:.1%}**  "
        f"*(GradientBoostingClassifier, n_estimators=1500)*"
    )

tab1, tab2, tab3, tab4 = st.tabs(
    ["Methodology", "Research papers", "Dataset", "Disclaimer"]
)

# ── Methodology ────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Pipeline overview")

    st.markdown("#### 1. Data preprocessing  *(notebook cells 6, 10, 13)*")
    st.markdown(
        """
        - Drop non-predictive identifier columns (Patient ID, name, location, etc.).
        - Keep only rows with a known Disorder Subclass (target).
        - Back-fill Genetic Disorder from the subclass → disorder mapping.
        - Fill remaining NaN: numeric → column mean; categorical → column mode.
        - Test set uses the fixed fill-value dictionary from notebook cell 13.
        """
    )

    st.markdown("#### 2. Feature engineering  *(notebook cells 62, 63, 65)*")
    st.markdown(
        """
        - One-hot encode 19 categorical columns **including Genetic Disorder**
          (Section 2 of the notebook uses Genetic Disorder as a feature).
        - Cast all Boolean dummies to float64.
        - Create aggregate features: average parental age, mean symptom score, total test score.
        - MinMaxScaler applied to blood cell count, white blood cell count, and prior abortions.
        """
    )

    st.markdown("#### 3. Model  *(notebook cells 47-51)*")
    st.markdown(
        """
        Best model from grid-search: `GradientBoostingClassifier` with
        `learning_rate=0.01`, `n_estimators=1500`, `max_depth=4`, `max_features='sqrt'`.
        80/20 train-test split, with an additional 25% of train held out for validation.
        """
    )

    st.markdown("#### 4. Explainability  *(XAI)*")
    st.markdown(
        """
        **SHAP** (`shap.TreeExplainer`) — decomposes each prediction into per-feature
        Shapley value contributions. Implements the *black-box outcome explanation problem*
        (Guidotti et al. 2018, Definition 2).

        **LIME** (`lime.lime_tabular.LimeTabularExplainer`) — fits a local weighted linear
        surrogate by generating 1000 neighbourhood samples. Implements the *agnostic
        local explanation* (Guidotti et al. 2018 § 7.2; Ribeiro et al. 2016).
        """
    )

# ── Papers ─────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Research papers")
    papers = [
        {
            "ref": "Paper 1",
            "title": "A Survey of Methods for Explaining Black Box Models",
            "authors": "Guidotti R., Monreale A., Ruggieri S., Turini F., Pedreschi D., Giannotti F.",
            "venue": "ACM Computing Surveys, 2018",
            "contribution": (
                "Provides the XAI taxonomy used throughout this project. "
                "Definition 2 defines the black-box outcome explanation problem — exactly what "
                "SHAP and LIME solve here. Section 7.2 classifies LIME as an agnostic "
                "explanator; Section 8 covers sensitivity analysis motivating SHAP over gradients."
            ),
        },
        {
            "ref": "Paper 2",
            "title": "Predicting Genetic Disorder and Types of Disorder Using Chain Classifier Approach",
            "authors": "Raza A., Rustam F., Siddiqui H.U.R., et al.",
            "venue": "Genes, MDPI, 2023",
            "contribution": (
                "Directly inspires this project's dataset, preprocessing pipeline, and model choice. "
                "Introduces the ETRF feature-engineering technique (ET + RF class probabilities) "
                "and the classifier-chain approach. Table 15 provides the benchmark metrics "
                "(84% macro accuracy, 0.12 Hamming loss, 92% α-evaluation score)."
            ),
        },
        {
            "ref": "Paper 3",
            "title": "Explainable Artificial Intelligence: Understanding, Visualizing and Interpreting Deep Learning Models",
            "authors": "Samek W., Wiegand T., Müller K.-R.",
            "venue": "arXiv, 2017",
            "contribution": (
                "Motivates the choice of decomposition-based explanation (SHAP) over "
                "sensitivity analysis. Fig. 2 quantitatively shows that LRP/decomposition "
                "outperforms gradient-based SA in perturbation evaluations, informing "
                "the waterfall and bar-chart design on the Explanation page."
            ),
        },
        {
            "ref": "Paper 4",
            "title": "Explainable AI to Identify Follicles that Optimize Clinical Outcomes During Assisted Conception",
            "authors": "Hanassab S., Nelson S.M., Akbarov A., et al.",
            "venue": "Nature Communications, 2025",
            "contribution": (
                "Demonstrates XAI in a real-world clinical multi-centre study (n=19,082). "
                "Validates permutation importance and SHAP beeswarm plots (Fig. 3b) for "
                "communicating feature contributions to clinicians — directly informing the "
                "SHAP visualisations and table designs in the Explanation page."
            ),
        },
    ]
    for p in papers:
        with st.expander(f"**{p['ref']}** — {p['title']}"):
            st.markdown(f"**Authors:** {p['authors']}")
            st.markdown(f"**Venue:** {p['venue']}")
            st.info(p["contribution"])

# ── Dataset ────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Dataset")
    st.markdown(
        """
        **Source:** HackerEarth Machine Learning Challenge — *Of Genomes and Genetics*  
        [Kaggle link](https://www.kaggle.com/datasets/aryarishabh/of-genomes-and-genetics-hackerearth-ml-challenge)

        | Property | Value |
        |---|---|
        | Training rows | 22,083 |
        | Test rows | 9,465 |
        | Raw features | 44 (+ Patient ID) |
        | Features after preprocessing | 68 |
        | Target 1 (Genetic Disorder) | 3 classes |
        | Target 2 (Disorder Subclass) | 9 classes |

        **9 subclasses:**  
        Alzheimer's · Cancer · Cystic fibrosis · Diabetes · Hemochromatosis ·  
        Leber's hereditary optic neuropathy · Leigh syndrome · Mitochondrial myopathy · Tay-Sachs

        **3 disorder categories:**  
        Mitochondrial genetic inheritance · Multifactorial genetic inheritance · Single-gene inheritance
        """
    )

# ── Disclaimer ─────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Disclaimer")
    st.error(
        """
        **Important — please read carefully.**

        This application is developed for **research and educational purposes only**.  
        It is **not** a certified medical device and must **not** be used as a substitute  
        for professional medical advice, diagnosis, or treatment.

        - Predictions are probabilistic and may be incorrect.
        - The training dataset is limited in size and geographic scope.
        - All clinical decisions must be made by a qualified healthcare professional.
        - Genetic test results must be confirmed by an accredited diagnostic laboratory.
        - The authors accept no liability for any clinical decisions made based on this tool.
        """
    )
