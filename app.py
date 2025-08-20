import streamlit as st
import pandas as pd
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Bank Marketing Predictor",
    page_icon="🏦",
    layout="wide"
)

# --- Load Pipeline and Unique Categories ---


@st.cache_resource
def load_artifacts():
    with open('bank_pipeline.pkl', 'rb') as f_pipeline:
        pipeline = pickle.load(f_pipeline)
    with open('unique_categories.pkl', 'rb') as f_categories:
        categories = pickle.load(f_categories)
    return pipeline, categories


pipeline, categories = load_artifacts()

# --- App Title and Description ---
st.title("🏦 Bank Marketing Campaign Predictor")
st.markdown(
    "Enter a client's details to predict whether they will subscribe to a term deposit.")
st.markdown("---")

# --- User Input ---
st.sidebar.header("Client & Campaign Details")

# Create columns for a cleaner layout
col1, col2, col3 = st.columns(3)

# Dictionary to hold user inputs
input_data = {}

with col1:
    st.subheader("Client Demographics")
    input_data['age'] = st.slider("Age", 18, 95, 40)
    input_data['job'] = st.selectbox("Job", categories['job'])
    input_data['marital'] = st.selectbox(
        "Marital Status", categories['marital'])
    input_data['education'] = st.selectbox(
        "Education Level", categories['education'])
    input_data['default'] = st.selectbox(
        "Has Credit in Default?", ['no', 'yes'])
    input_data['housing'] = st.selectbox("Has Housing Loan?", ['no', 'yes'])
    input_data['loan'] = st.selectbox("Has Personal Loan?", ['no', 'yes'])

with col2:
    st.subheader("Last Contact Details")
    input_data['contact'] = st.selectbox(
        "Contact Communication Type", categories['contact'])
    input_data['month'] = st.selectbox(
        "Last Contact Month", categories['month'])
    input_data['day'] = st.slider("Last Contact Day of Month", 1, 31, 15)
    input_data['balance'] = st.number_input(
        "Average Yearly Balance (€)", value=1500)

with col3:
    st.subheader("Campaign History")
    input_data['campaign'] = st.slider(
        "Contacts During This Campaign", 1, 65, 2)
    input_data['pdays'] = st.slider(
        "Days Since Last Contact (Previous Campaign)", -1, 900, -1)
    st.info("Note: -1 for 'pdays' means the client was not previously contacted.")
    input_data['previous'] = st.slider(
        "Contacts Before This Campaign", 0, 280, 0)
    input_data['poutcome'] = st.selectbox(
        "Outcome of Previous Campaign", categories['poutcome'])

# --- Prediction Logic ---
if st.button("Predict Subscription", type="primary"):

    # 1.The pipeline's scaler expects numbers, not 'yes'/'no' strings.
    binary_cols_to_convert = ['default', 'housing', 'loan']
    for col in binary_cols_to_convert:
        input_data[col] = 1 if input_data[col] == 'yes' else 0
    # 2. Convert user input into a DataFrame
    input_df = pd.DataFrame([input_data])

    # 3. Make a prediction (0 for No, 1 for Yes)
    prediction = pipeline.predict(input_df)[0]
    prediction_proba = pipeline.predict_proba(input_df)[0]

    # --- Display the result ---
    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("**Prediction: This client is LIKELY to subscribe.**")
        st.write(
            f"Probability of Subscribing: **{prediction_proba[1]*100:.2f}%**")
    else:
        st.error("**Prediction: This client is UNLIKELY to subscribe.**")
        st.write(
            f"Probability of Not Subscribing: **{prediction_proba[0]*100:.2f}%**")

st.markdown("---")
st.info("The model predicts whether a client will subscribe to a term deposit based on their demographic and campaign details. The prediction is made using a machine learning pipeline trained on historical bank marketing data.")
