import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📊",
    layout="wide"
)

model = joblib.load("churn_model.pkl")
data = pd.read_csv("customer_churn.csv")

st.title("📊 Customer Churn Prediction System")
st.write(
    "Predict whether a customer is likely to leave the company "
    "using a Random Forest Machine Learning model."
)

st.divider()

total_customers = len(data)
churned_customers = (data["Churn"] == "Yes").sum()
retained_customers = (data["Churn"] == "No").sum()
churn_rate = (churned_customers / total_customers) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Retained Customers", retained_customers)
col3.metric("Churned Customers", churned_customers)
col4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.divider()

st.subheader("👤 Enter Customer Details")

left, right = st.columns(2)

with left:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=75,
        value=30
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    tenure_months = st.slider(
        "Tenure (Months)",
        min_value=1,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=20.0,
        max_value=120.0,
        value=60.0
    )

with right:
    contract_type = st.selectbox(
        "Contract Type",
        ["Month-to-Month", "One Year", "Two Year"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber Optic", "No"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic Check",
            "Credit Card",
            "Bank Transfer",
            "Mailed Check"
        ]
    )

total_charges = monthly_charges * tenure_months

st.info(
    f"Estimated Total Charges: {total_charges:,.2f}"
)

st.divider()

if st.button(
    "🔍 Predict Customer Churn",
    type="primary",
    use_container_width=True
):
    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Tenure_Months": [tenure_months],
        "Monthly_Charges": [monthly_charges],
        "Total_Charges": [total_charges],
        "Contract_Type": [contract_type],
        "Internet_Service": [internet_service],
        "Tech_Support": [tech_support],
        "Payment_Method": [payment_method]
    })

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)
    yes_index = classes.index("Yes")
    churn_probability = probabilities[yes_index] * 100

    st.subheader("🎯 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == "Yes":
            st.error(
                "⚠️ High Risk: Customer is likely to churn."
            )
        else:
            st.success(
                "✅ Low Risk: Customer is likely to stay."
            )

    with result_col2:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.2f}%"
        )

    st.progress(int(churn_probability))

    if churn_probability >= 70:
        st.warning(
            "Immediate customer retention action is recommended."
        )
    elif churn_probability >= 40:
        st.info(
            "Customer should be monitored and offered support."
        )
    else:
        st.success(
            "Customer currently shows a low churn risk."
        )

st.divider()

st.subheader("📈 Customer Analytics")

chart_data = (
    data["Churn"]
    .value_counts()
    .rename_axis("Status")
    .reset_index(name="Customers")
)

st.bar_chart(
    chart_data,
    x="Status",
    y="Customers"
)

st.divider()

st.caption(
    "Machine Learning Model: Random Forest Classifier | "
    "Model Accuracy: 92%"
)