import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("customer_support_tickets.csv")

# Target column
TARGET_COLUMN = "Customer Satisfaction Rating"

# 🔹 DROP ROWS WITH MISSING TARGET
df = df.dropna(subset=[TARGET_COLUMN])

# 🔹 DROP NON-PREDICTIVE / ID / TEXT COLUMNS
df = df.drop(columns=[
    "Ticket ID",
    "Customer Name",
    "Customer Email",
    "Ticket Subject",
    "Ticket Description",
    "Date of Purchase"
])

# Features & target
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y),

joblib.dump(model, "customer_model.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("✅ Customer Support Satisfaction model trained successfully")
