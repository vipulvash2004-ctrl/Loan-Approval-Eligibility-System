import json
import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/loan_eligibility_model.joblib"
META_PATH = "models/metadata.json"

st.set_page_config(page_title="Loan Approval Eligibility System", page_icon="🏦", layout="wide")
st.title("🏦 Loan Approval Eligibility System")
st.write(
    "A machine-learning demonstration that predicts the class found in the historical "
    "training dataset. Complete the applicant details and click **Check Eligibility**."
)
st.caption("Academic project | SVM and Random Forest comparison")

if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("Model files are missing. Run `python train_model.py --data data/train.csv` first.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

model, metadata = load_artifacts()
st.info(f"Selected model: **{metadata['selected_model']}**")

st.subheader("Applicant information")
user_values = {}
with st.form("loan_application"):
    columns = st.columns(2)
    for i, feature in enumerate(metadata["features"]):
        with columns[i % 2]:
            name = feature["name"]
            if feature["type"] == "number":
                default = float(feature.get("default", 0))
                minimum = float(feature.get("min", default))
                maximum = float(feature.get("max", default + 100))
                if minimum >= maximum:
                    maximum = minimum + 1.0
                user_values[name] = st.number_input(
                    name, min_value=minimum, max_value=maximum,
                    value=min(max(default, minimum), maximum)
                )
            else:
                options = feature.get("options", ["Unknown"])
                default = feature.get("default", options[0])
                index = options.index(default) if default in options else 0
                user_values[name] = st.selectbox(name, options, index=index)

    submitted = st.form_submit_button("Check Eligibility", type="primary")

if submitted:
    input_df = pd.DataFrame([user_values], columns=metadata["feature_columns"])
    prediction = str(model.predict(input_df)[0])
    st.subheader("Prediction result")
    if prediction.strip().upper() in ["Y", "YES", "APPROVED", "1"]:
        st.success(f"Predicted dataset class: {prediction} (commonly interpreted as approved)")
    else:
        st.warning(f"Predicted dataset class: {prediction} (check your dataset's label mapping)")
    st.write("This is a model prediction, not a guaranteed lending decision.")

with st.expander("About this project"):
    st.write(
        "The training script imputes missing values, encodes categorical variables, scales "
        "numeric variables for SVM, trains SVM and Random Forest, and compares Precision, "
        "Recall and F1-Score."
    )

st.warning(
    "Educational use only. This prototype is not a real credit decision system, loan offer, "
    "financial advice, or guarantee of approval. Do not enter real confidential applicant data."
)
