
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Load Final Trained Model
# --------------------------------------------------

model_path = Path(__file__).parent / "churn_prediction_model.pkl"

model_bundle = joblib.load(model_path)

model = model_bundle['model']
threshold = model_bundle['threshold']
features = model_bundle['features']

# --------------------------------------------------
# 2. Streamlit Page
# --------------------------------------------------

st.title("FinTech Customer Churn Prediction")
st.write("Predict customer churn risk using Machine Learning.")

st.header("Enter Customer Details")

# --------------------------------------------------
# 3. Customer Input Form
# --------------------------------------------------

with st.form("customer_form"):

    age = st.number_input("Age", min_value=18, max_value=90, value=30)

    region = st.selectbox(
        "Region", ["Metro", "Tier 1", "Tier 2", "Rural"]
    )

    employment_type = st.selectbox(
        "Employment Type",
        ["Salaried", "Self-employed", "Gig/Contract",
         "Unemployed", "Student"]
    )

    annual_income_inr = st.number_input(
        "Annual Income (INR)", min_value=0, value=500000
    )

    account_tenure_months = st.number_input(
        "Account Tenure (Months)", min_value=0, value=24
    )

    app_plan = st.selectbox(
        "App Plan", ["Basic", "Plus", "Premium"]
    )

    risk_segment = st.selectbox(
        "Risk Segment", ["Low", "Medium", "High"]
    )

    monthly_transactions = st.number_input(
        "Monthly Transactions", min_value=0, value=10
    )

    monthly_spend_inr = st.number_input(
        "Monthly Spend (INR)", min_value=0.0, value=1000.0
    )

    average_balance_inr = st.number_input(
        "Average Balance (INR)", min_value=0.0, value=10000.0
    )

    failed_payments_6m = st.number_input(
        "Failed Payments (Last 6 Months)", min_value=0, value=0
    )

    support_tickets_6m = st.number_input(
        "Support Tickets (Last 6 Months)", min_value=0, value=0
    )

    days_since_last_login = st.number_input(
        "Days Since Last Login", min_value=0, value=5
    )

    has_savings_goal = st.selectbox(
        "Has Savings Goal?", [0, 1]
    )

    auto_save_enabled = st.selectbox(
        "Auto Save Enabled?", [0, 1]
    )

    submit = st.form_submit_button("Predict Churn")

# --------------------------------------------------
# 4. Prediction and Risk Categorization
# --------------------------------------------------

if submit:

    customer_data = pd.DataFrame([{
        'age': age,
        'region': region,
        'employment_type': employment_type,
        'annual_income_inr': annual_income_inr,
        'account_tenure_months': account_tenure_months,
        'app_plan': app_plan,
        'risk_segment': risk_segment,
        'monthly_transactions': monthly_transactions,
        'monthly_spend_inr': monthly_spend_inr,
        'average_balance_inr': average_balance_inr,
        'failed_payments_6m': failed_payments_6m,
        'support_tickets_6m': support_tickets_6m,
        'days_since_last_login': days_since_last_login,
        'has_savings_goal': has_savings_goal,
        'auto_save_enabled': auto_save_enabled
    }], columns=features)

    # Predict churn probability
    churn_probability = model.predict_proba(customer_data)[0][1]

    # Apply optimized threshold
    prediction = int(churn_probability >= threshold)

    
    # Display prediction results
    st.subheader("Churn Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{threshold * 100:.0f}%"
        )

    # Probability visualization
    st.write("Churn Probability Indicator")
    st.progress(float(churn_probability))

    # Prediction status
    if prediction == 1:
        st.error("Customer is predicted to churn.")
    else:
        st.success("Customer is predicted not to churn.")

    # Risk categorization
    if churn_probability < 0.12:
        risk_category = "Low Risk"
    elif churn_probability < threshold:
        risk_category = "Medium Risk"
    else:
        risk_category = "High Risk"

    st.subheader("Customer Risk Category")

    if risk_category == "High Risk":
        st.error("High Risk")
        st.info(
            "Recommendation: Consider personalized retention offers, "
            "customer engagement campaigns and follow-up communication."
        )

    elif risk_category == "Medium Risk":
        st.warning("Medium Risk")
        st.info(
            "Recommendation: Monitor customer activity and encourage "
            "regular transactions and savings engagement."
        )

    else:
        st.success("Low Risk")
        st.info(
            "Recommendation: Continue regular engagement and "
            "positive customer experience initiatives."
        )

    # Model information
    with st.expander("Model Information"):
        st.write("Model: Logistic Regression")
        st.write(f"Decision Threshold: {threshold}")
        st.write("Target: Customer churn within 90 days")
