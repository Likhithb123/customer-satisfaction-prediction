import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Satisfaction Prediction",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Customer Satisfaction Prediction")
st.caption("Predict customer satisfaction based on support ticket details")

# ---------------- PATHS ----------------
DATA_PATH = "customer_support_tickets.csv"
MODEL_PATH = "customer_model.pkl"
COL_PATH = "model_columns.pkl"

# ---------------- LOAD / TRAIN MODEL ----------------
if not os.path.exists(MODEL_PATH):
    df = pd.read_csv(DATA_PATH)

    TARGET_COLUMN = "Customer Satisfaction Rating"

    # Remove rows with missing target
    df = df.dropna(subset=[TARGET_COLUMN])

    # Drop non-predictive columns
    df = df.drop(columns=[
        "Ticket ID",
        "Customer Name",
        "Customer Email",
        "Ticket Subject",
        "Ticket Description",
        "Date of Purchase"
    ])

    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    X = pd.get_dummies(X, drop_first=True)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(X.columns.tolist(), COL_PATH)
else:
    model = joblib.load(MODEL_PATH)

columns = joblib.load(COL_PATH)

st.divider()

# ---------------- INITIALIZE SESSION STATE ----------------
def init_state():
    defaults = {
        "customer_age": 18,
        "customer_gender": "Select",
        "product": "Select",
        "ticket_type": "Select",
        "ticket_priority": "Select",
        "ticket_channel": "Select",
        "first_response_time": 0.0,
        "resolution_time": 0.0,
        "resolution_status": "Select"
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ---------------- USER INPUTS ----------------
st.subheader("📝 Enter Ticket Details")

customer_age = st.number_input(
    "Customer Age",
    min_value=1,
    max_value=100,
    key="customer_age"
)

customer_gender = st.selectbox(
    "Customer Gender",
    ["Select", "Male", "Female"],
    key="customer_gender"
)

product = st.selectbox(
    "Product Purchased",
    ["Select", "Product A", "Product B", "Product C"],
    key="product"
)

ticket_type = st.selectbox(
    "Ticket Type",
    ["Select", "Technical Issue", "Billing Issue", "Account Issue", "Other"],
    key="ticket_type"
)

ticket_priority = st.selectbox(
    "Ticket Priority",
    ["Select", "Low", "Medium", "High"],
    key="ticket_priority"
)

ticket_channel = st.selectbox(
    "Ticket Channel",
    ["Select", "Email", "Phone", "Chat"],
    key="ticket_channel"
)

first_response_time = st.number_input(
    "First Response Time (hours)",
    min_value=0.0,
    key="first_response_time"
)

resolution_time = st.number_input(
    "Time to Resolution (hours)",
    min_value=0.0,
    key="resolution_time"
)

resolution_status = st.selectbox(
    "Resolution Status",
    ["Select", "Resolved", "Unresolved"],
    key="resolution_status"
)

# ---------------- PREDICTION ----------------
if st.button("🎯 Predict Satisfaction"):

    if "Select" in [
        customer_gender,
        product,
        ticket_type,
        ticket_priority,
        ticket_channel,
        resolution_status
    ]:
        st.warning("⚠️ Please fill all fields before prediction.")
        st.stop()

    input_dict = {
        "Customer Age": customer_age,
        "Customer Gender": customer_gender,
        "Product Purchased": product,
        "Ticket Type": ticket_type,
        "Ticket Priority": ticket_priority,
        "Ticket Channel": ticket_channel,
        "First Response Time": first_response_time,
        "Time to Resolution": resolution_time,
        "Resolution": resolution_status
    }

    input_df = pd.DataFrame([input_dict])
    input_encoded = pd.get_dummies(input_df)

    for col in columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    input_encoded = input_encoded[columns]

    prediction = model.predict(input_encoded)[0]
    probabilities = model.predict_proba(input_encoded)[0]

    st.success(
        f"⭐ Predicted Customer Satisfaction Rating: **{prediction} / 5**"
    )

    st.subheader("📊 Prediction Confidence")
    for i, prob in enumerate(probabilities, start=1):
        st.write(f"Rating {i}: {prob*100:.2f}%")

# ---------------- RESET FORM ----------------
if st.button("🔄 Reset Form"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

st.divider()
st.caption("Built using Machine Learning & Streamlit")
