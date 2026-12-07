import streamlit as st
import pickle
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "loan_prediction_model.pkl"

@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)

try:
    model = load_model()
except (FileNotFoundError, EOFError, pickle.UnpicklingError) as error:
    st.error("The loan prediction model is unavailable. Please retrain the model.")
    st.stop()

st.title("🏦 Loan Approval Prediction System")

st.write(
    "Enter applicant details to predict whether the loan "
    "will be approved or rejected."
)

st.divider()

# Input Features
col1, col2 = st.columns(2)

with col1:
    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )
    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )
    dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=2)
    annual_income = st.number_input("Annual Income", min_value=0, value=9600000)
    loan_amount = st.number_input("Loan Amount", min_value=0, value=29900000)

with col2:
    loan_term = st.number_input("Loan Term (Years)", min_value=1, value=12)
    cibil_score = st.number_input("CIBIL Score", min_value=300, max_value=900, value=778)
    residential_assets = st.number_input("Residential Assets Value", min_value=0, value=2400000)
    commercial_assets = st.number_input("Commercial Assets Value", min_value=0, value=17600000)
    luxury_assets = st.number_input("Luxury Assets Value", min_value=0, value=22700000)
    bank_assets = st.number_input("Bank Asset Value", min_value=0, value=8000000)

# Prediction
if st.button("Predict Loan Approval", use_container_width=True):

    input_data = pd.DataFrame({
        'no_of_dependents': [dependents],
        'education': [education],
        'self_employed': [self_employed],
        'income_annum': [annual_income],
        'loan_amount': [loan_amount],
        'loan_term': [loan_term],
        'cibil_score': [cibil_score],
        'residential_assets_value': [residential_assets],
        'commercial_assets_value': [commercial_assets],
        'luxury_assets_value': [luxury_assets],
        'bank_asset_value': [bank_assets]
    })

    prediction = model.predict(input_data)

    st.divider()

    if prediction[0] == 1:
        st.success("🎉 Loan Approved!")
    else:
        st.error("❌ Loan Rejected!")