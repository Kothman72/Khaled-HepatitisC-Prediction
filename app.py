"""Streamlit front end for the Hepatitis C prediction pipeline.

Run with:  streamlit run app.py
The model must first be produced by the notebook and saved in the model/ folder.
"""

import pandas as pd
import streamlit as st

from hcv_pipeline import CLASS_LABELS, MODEL_PATH, load_pipeline


@st.cache_resource
def get_model():
    return load_pipeline()


st.title("Hepatitis C prediction")
st.write("Enter a patient's blood test results to estimate the diagnosis category.")

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Run the notebook first so it saves the pipeline into the model/ folder."
    )
    st.stop()

model = get_model()

with st.form("patient_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=45)
        sex = st.selectbox("Sex", options=["m", "f"], format_func=lambda s: "Male" if s == "m" else "Female")
        alb = st.number_input("ALB (albumin, g/L)", min_value=0.0, value=40.0)
        alp = st.number_input("ALP (alkaline phosphatase, U/L)", min_value=0.0, value=60.0)
        alt = st.number_input("ALT (alanine aminotransferase, U/L)", min_value=0.0, value=30.0)
        ast = st.number_input("AST (aspartate aminotransferase, U/L)", min_value=0.0, value=30.0)
    with col2:
        bil = st.number_input("BIL (bilirubin, µmol/L)", min_value=0.0, value=10.0)
        che = st.number_input("CHE (cholinesterase, kU/L)", min_value=0.0, value=8.0)
        chol = st.number_input("CHOL (cholesterol, mmol/L)", min_value=0.0, value=5.0)
        crea = st.number_input("CREA (creatinine, µmol/L)", min_value=0.0, value=80.0)
        ggt = st.number_input("GGT (gamma-glutamyl transferase, U/L)", min_value=0.0, value=25.0)
        prot = st.number_input("PROT (total protein, g/L)", min_value=0.0, value=72.0)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    patient = pd.DataFrame(
        [
            {
                "Age": age,
                "Sex": sex,
                "ALB": alb,
                "ALP": alp,
                "ALT": alt,
                "AST": ast,
                "BIL": bil,
                "CHE": che,
                "CHOL": chol,
                "CREA": crea,
                "GGT": ggt,
                "PROT": prot,
            }
        ]
    )
    code = int(model.predict(patient)[0])
    probabilities = model.predict_proba(patient)[0]

    st.subheader(f"Predicted category: {CLASS_LABELS[code]}")
    st.caption("This is a screening aid, not a medical diagnosis. Confirm results with a clinician.")

    results = pd.DataFrame(
        {
            "Category": [CLASS_LABELS[int(c)] for c in model.classes_],
            "Probability": [round(float(p), 3) for p in probabilities],
        }
    )
    st.dataframe(results, width="stretch", hide_index=True)
