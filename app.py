from io import BytesIO

import pandas as pd
import streamlit as st

from model import CLASSES, FEATURES, NUMERIC_FEATURES, prepare_patient, train_and_evaluate


st.set_page_config(page_title="Hepatitis C Prediction", layout="wide")
st.title("Hepatitis C Prediction")
st.warning(
    "Research and education only. This model is not clinically validated and must not "
    "be used for diagnosis, treatment, or decisions about blood donation."
)
st.write(
    "Upload a labeled HCV dataset to train a model locally in this session. "
    "The results depend on the dataset and are not a substitute for clinical assessment."
)

uploaded = st.file_uploader("HCV training data (CSV)", type="csv")
file_bytes = uploaded.getvalue() if uploaded is not None else None
if file_bytes != st.session_state.get("training_file"):
    st.session_state.pop("results", None)
    st.session_state.pop("training_file", None)

if uploaded is not None and st.button("Train and evaluate"):
    if len(file_bytes) > 10 * 1024 * 1024:
        st.error("Please upload a CSV smaller than 10 MB.")
    else:
        try:
            data = pd.read_csv(BytesIO(file_bytes))
            with st.spinner("Training model..."):
                results = train_and_evaluate(data)
            st.session_state["results"] = results
            st.session_state["training_file"] = file_bytes
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
            st.session_state.pop("results", None)
            st.session_state.pop("training_file", None)
            st.error(f"Could not train the model: {error}")

if "results" not in st.session_state:
    st.info("Upload a CSV and select Train and evaluate to begin. See the README for the required columns.")
    st.stop()

results = st.session_state["results"]
st.header("Dataset and held-out evaluation")
st.write(
    f"Training rows: {results['train_size']} · Test rows: {results['test_size']}. "
    "The split reserves approximately 20% of each category for testing."
)
st.caption(
    "A small or imbalanced test set can give misleading results. This single split "
    "does not establish performance on other populations."
)
left, right = st.columns(2)
left.metric("Test accuracy", f"{results['accuracy']:.1%}")
right.metric("Test macro F1", f"{results['macro_f1']:.3f}")
st.subheader("Category distribution")
st.bar_chart(results["counts"].rename("Rows"))
st.subheader("Per-category performance")
st.dataframe(results["report"].round(3))
st.subheader("Confusion matrix")
st.caption("Rows are actual categories; columns are predicted categories.")
st.dataframe(results["confusion"])

st.header("Predict for one patient")
st.caption(
    "Use the same measurement units and population as the training data. "
    "Age and at least one laboratory measurement are required; blank values are imputed."
)
units = {
    "Age": "years", "ALB": "g/L", "ALP": "U/L", "ALT": "U/L", "AST": "U/L",
    "BIL": "µmol/L", "CHE": "kU/L", "CHOL": "mmol/L", "CREA": "µmol/L",
    "GGT": "U/L", "PROT": "g/L",
}
with st.form("patient"):
    values = {}
    columns = st.columns(3)
    for index, feature in enumerate(NUMERIC_FEATURES):
        values[feature] = columns[index % 3].text_input(f"{feature} ({units[feature]})")
    sex = st.selectbox("Sex (as recorded in the dataset)", ["Not provided", "Female", "Male"])
    values["Sex"] = {"Not provided": "", "Female": "f", "Male": "m"}[sex]
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        patient = prepare_patient(values)
        model = results["model"]
        predicted = model.predict(patient)[0]
        probabilities = pd.Series(
            model.predict_proba(patient)[0], index=model.classes_
        ).reindex(CLASSES, fill_value=0)
        missing = [feature for feature in FEATURES if pd.isna(patient.loc[0, feature])]
        st.subheader(f"Predicted category: {predicted}")
        if missing:
            st.info(f"Imputed missing inputs: {', '.join(missing)}.")
        st.caption("Model scores are not calibrated clinical risks or diagnostic probabilities.")
        st.bar_chart(probabilities.rename("Model score"))
    except ValueError as error:
        st.error(str(error))
