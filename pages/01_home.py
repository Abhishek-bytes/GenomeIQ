"""
pages/01_home.py
Patient input form. All fields mirror the train.csv columns.
Saves input dict to st.session_state and tells user to navigate to Results.
"""
import streamlit as st

st.title("🧬 Genetic Disorder Predictor")
st.markdown(
    "Fill in the patient information below and click **Predict** to identify "
    "the most likely genetic disorder subclass and receive personalised recommendations."
)
st.divider()

with st.form("patient_form"):

    # ── Demographics ───────────────────────────────────────────────────────────
    st.subheader("Patient demographics")
    c1, c2, c3 = st.columns(3)
    patient_age = c1.number_input("Patient age (years)", 0, 120, 5)
    mother_age  = c2.number_input("Mother's age",        10, 80,  30)
    father_age  = c3.number_input("Father's age",        10, 90,  32)

    gender = st.selectbox("Gender", ["Male", "Female", "Ambiguous"])
    status = st.selectbox("Patient status", ["Alive", "Deceased"])

    st.divider()

    # ── Genetic history ────────────────────────────────────────────────────────
    st.subheader("Genetic history")
    c4, c5 = st.columns(2)
    genes_mother     = c4.selectbox("Genes in mother's side", ["Yes", "No"])
    maternal_gene    = c4.selectbox("Maternal gene",          ["Yes", "No"])
    inherited_father = c5.selectbox("Inherited from father",  ["Yes", "No"])
    paternal_gene    = c5.selectbox("Paternal gene",          ["Yes", "No"])

    st.divider()

    # ── Clinical measurements ──────────────────────────────────────────────────
    st.subheader("Clinical measurements")
    c6, c7 = st.columns(2)
    blood_cell = c6.number_input("Blood cell count (mcL)",
                                 0.0, 10.0, 4.9, format="%.3f")
    wbc        = c6.number_input("White blood cell count (thousand/µL)",
                                 0.0, 20.0, 7.5, format="%.3f")
    prev_abort = c6.number_input("No. of previous abortions", 0, 20, 0)

    resp_rate  = c7.selectbox("Respiratory rate",
                              ["Normal (30-60)", "Tachypnea"])
    heart_rate = c7.selectbox("Heart rate", ["Normal", "Tachypnea"])
    blood_test = c7.selectbox("Blood test result",
                              ["normal", "inconclusive",
                               "slightly abnormal", "abnormal"])

    st.divider()

    # ── Diagnostic tests 1-5 ──────────────────────────────────────────────────
    st.subheader("Diagnostic tests (Test 1 – 5)")
    tc = st.columns(5)
    test1 = tc[0].number_input("Test 1", value=0.0, format="%.2f")
    test2 = tc[1].number_input("Test 2", value=0.0, format="%.2f")
    test3 = tc[2].number_input("Test 3", value=0.0, format="%.2f")
    test4 = tc[3].number_input("Test 4", value=0,   step=1)
    test5 = tc[4].number_input("Test 5", value=0,   step=1)

    st.divider()

    # ── Symptoms ───────────────────────────────────────────────────────────────
    st.subheader("Symptoms  (0 = absent, 1 = present)")
    sc = st.columns(5)
    s1 = sc[0].number_input("Symptom 1", 0, 1, 0)
    s2 = sc[1].number_input("Symptom 2", 0, 1, 0)
    s3 = sc[2].number_input("Symptom 3", 0, 1, 0)
    s4 = sc[3].number_input("Symptom 4", 0, 1, 0)
    s5 = sc[4].number_input("Symptom 5", 0, 1, 0)

    st.divider()

    # ── Maternal & birth history ───────────────────────────────────────────────
    st.subheader("Maternal & birth history")
    c8, c9 = st.columns(2)

    birth_asphyxia  = c8.selectbox("Birth asphyxia",
                                   ["No record", "Yes", "No", "Not available"])
    birth_defects   = c8.selectbox("Birth defects", ["Singular", "Multiple"])
    autopsy         = c8.selectbox(
        "Autopsy shows birth defect (if applicable)",
        ["None", "Single gene", "Multigenic", "Microdeletions", "Not applicable"])
    folic_acid      = c8.selectbox("Folic acid details (peri-conceptional)",
                                   ["Yes", "No"])

    maternal_ill    = c9.selectbox("H/O serious maternal illness", ["Yes", "No"])
    radiation       = c9.selectbox("H/O radiation exposure (x-ray)",
                                   ["Yes", "No", "Not applicable"])
    substance       = c9.selectbox("H/O substance abuse",
                                   ["Yes", "No", "Not applicable", "-"])
    ivf             = c9.selectbox("Assisted conception IVF/ART", ["Yes", "No"])
    prev_anomalies  = c9.selectbox(
        "History of anomalies in previous pregnancies", ["Yes", "No"])

    submitted = st.form_submit_button(
        "🔬  Predict", use_container_width=True, type="primary"
    )

# ── On submit ──────────────────────────────────────────────────────────────────
if submitted:
    st.session_state["patient_input"] = {
        "Patient Age":                      patient_age,
        "Mother's age":                     mother_age,
        "Father's age":                     father_age,
        "Gender":                           gender,
        "Status":                           status,
        "Genes in mother's side":           genes_mother,
        "Maternal gene":                    maternal_gene,
        "Inherited from father":            inherited_father,
        "Paternal gene":                    paternal_gene,
        "Blood cell count (mcL)":           blood_cell,
        "White Blood cell count (thousand per microliter)": wbc,
        "No. of previous abortion":         prev_abort,
        "Respiratory Rate (breaths/min)":   resp_rate,
        "Heart Rate (rates/min":            heart_rate,
        "Blood test result":                blood_test,
        "Test 1": test1, "Test 2": test2, "Test 3": test3,
        "Test 4": test4, "Test 5": test5,
        "Symptom 1": s1, "Symptom 2": s2, "Symptom 3": s3,
        "Symptom 4": s4, "Symptom 5": s5,
        "Birth asphyxia":                   birth_asphyxia,
        "Birth defects":                    birth_defects,
        "Autopsy shows birth defect (if applicable)": autopsy,
        "Folic acid details (peri-conceptional)": folic_acid,
        "H/O serious maternal illness":     maternal_ill,
        "H/O radiation exposure (x-ray)":   radiation,
        "H/O substance abuse":              substance,
        "Assisted conception IVF/ART":      ivf,
        "History of anomalies in previous pregnancies": prev_anomalies,
    }
    st.session_state["prediction_ready"] = False
    st.success("Patient data saved! Navigate to **Results** in the sidebar.")
