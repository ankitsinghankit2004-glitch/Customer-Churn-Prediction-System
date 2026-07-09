import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv("customer_churn.csv")

print("=" * 60)
print("CUSTOMER CHURN PREDICTION SYSTEM")
print("=" * 60)

print("\nDataset loaded successfully!")
print(f"Dataset Shape: {data.shape}")

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Separate features and target
X = data.drop(columns=["Customer_ID", "Churn"])
y = data["Churn"]

# Numerical columns
numerical_features = [
    "Age",
    "Tenure_Months",
    "Monthly_Charges",
    "Total_Charges"
]

# Categorical columns
categorical_features = [
    "Gender",
    "Contract_Type",
    "Internet_Service",
    "Tech_Support",
    "Payment_Method"
]

# Data preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)

# Complete Machine Learning pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining Records: {len(X_train)}")
print(f"Testing Records: {len(X_test)}")

# Train model
print("\nTraining Random Forest model...")
pipeline.fit(X_train, y_train)

# Make predictions
y_pred = pipeline.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy Score: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save trained model
joblib.dump(pipeline, "churn_model.pkl")

print("\nModel saved successfully as 'churn_model.pkl'")
print("=" * 60)