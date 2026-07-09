import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Total number of customers
num_customers = 1000

# Generate customer data
customer_ids = [f"CUST{i:04d}" for i in range(1, num_customers + 1)]

age = np.random.randint(18, 76, num_customers)

gender = np.random.choice(
    ["Male", "Female"],
    num_customers
)

tenure_months = np.random.randint(1, 73, num_customers)

monthly_charges = np.round(
    np.random.uniform(20, 120, num_customers),
    2
)

total_charges = np.round(
    monthly_charges * tenure_months,
    2
)

contract_type = np.random.choice(
    ["Month-to-Month", "One Year", "Two Year"],
    num_customers,
    p=[0.5, 0.3, 0.2]
)

internet_service = np.random.choice(
    ["DSL", "Fiber Optic", "No"],
    num_customers,
    p=[0.35, 0.5, 0.15]
)

tech_support = np.random.choice(
    ["Yes", "No"],
    num_customers,
    p=[0.4, 0.6]
)

payment_method = np.random.choice(
    [
        "Electronic Check",
        "Credit Card",
        "Bank Transfer",
        "Mailed Check"
    ],
    num_customers
)

# Create realistic churn probability
churn_probability = (
    0.15
    + (contract_type == "Month-to-Month") * 0.25
    + (monthly_charges > 80) * 0.15
    + (tech_support == "No") * 0.15
    + (tenure_months < 12) * 0.15
)

churn_probability = np.clip(churn_probability, 0, 0.90)

churn = np.where(
    np.random.random(num_customers) < churn_probability,
    "Yes",
    "No"
)

# Create DataFrame
data = pd.DataFrame({
    "Customer_ID": customer_ids,
    "Age": age,
    "Gender": gender,
    "Tenure_Months": tenure_months,
    "Monthly_Charges": monthly_charges,
    "Total_Charges": total_charges,
    "Contract_Type": contract_type,
    "Internet_Service": internet_service,
    "Tech_Support": tech_support,
    "Payment_Method": payment_method,
    "Churn": churn
})

# Save dataset as CSV file
data.to_csv("customer_churn.csv", index=False)

print("Dataset generated successfully!")
print(f"Total customers: {len(data)}")
print("\nFirst 5 records:")
print(data.head())