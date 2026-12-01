import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier

os.makedirs("outputs", exist_ok=True)

CSV_PATH = "data/german_credit.csv"

# 1. Load German Credit dataset from local CSV
print(f"Loading German Credit dataset from {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)

# Clean quotes from column names and string values (common in OpenML/ARFF CSV exports)
df.columns = df.columns.str.strip("'\" ")
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.strip("'\" ")

# Identify target column automatically ('class', 'Class', or 'credit_risk')
target_col = next((c for c in ["class", "Class", "credit_risk"] if c in df.columns), df.columns[-1])

X = df.drop(columns=[target_col])
# Target: 'good' or 1 -> 1 (Approved), 'bad' or 0/2 -> 0 (Rejected)
if df[target_col].dtype == object:
    y = (df[target_col].str.lower() == "good").astype(int)
else:
    y = (df[target_col] == 1).astype(int)

# Encode categorical columns while preserving feature names
cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
encoder = OrdinalEncoder()
X[cat_cols] = encoder.fit_transform(X[cat_cols])

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train Black-Box Model (Random Forest)
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    random_state=42
)
model.fit(X_train, y_train)

# 3. Traditional Evaluation
y_pred = model.predict(X_test)
print("\n--- TRADITIONAL METRICS (PHASE 1) ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2%}")
print(f"F1-Score : {f1_score(y_test, y_pred):.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Rejected (0)", "Approved (1)"]))

# Save artifacts for downstream phases
joblib.dump({
    "model": model,
    "X_train": X_train,
    "X_test": X_test,
    "y_test": y_test,
    "encoder": encoder,
    "cat_cols": cat_cols
}, "outputs/01_artifacts.joblib")
print("Artifacts saved to outputs/01_artifacts.joblib")