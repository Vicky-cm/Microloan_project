import pandas as pd  # type: ignore
import numpy as np # type: ignore
import joblib # type: ignore
import os
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.ensemble import RandomForestClassifier  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.metrics import accuracy_score  # type: ignore

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

# Create synthetic dataset
np.random.seed(42)
data = {
    "income": np.random.randint(10000, 100000, 1000),
    "age": np.random.randint(21, 60, 1000),
    "employment_years": np.random.randint(0, 15, 1000),
    "loan_amount": np.random.randint(1000, 50000, 1000),
    "credit_history": np.random.choice([0, 1], 1000),
}

df = pd.DataFrame(data)

# Loan approval logic
df["approved"] = (
    (df["income"] > 30000) &
    (df["employment_years"] >= 2) &
    (df["credit_history"] == 1) &
    (df["loan_amount"] < df["income"] * 0.5)
).astype(int)

# Save dataset
df.to_csv("data/loan_data.csv", index=False)

# Split data
X = df.drop("approved", axis=1)
y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
accuracy = accuracy_score(y_test, model.predict(X_test))
print("Model Accuracy:", accuracy)

# Save model and scaler
joblib.dump((model, scaler), "artifacts/model.joblib")
print("Model saved successfully!")
