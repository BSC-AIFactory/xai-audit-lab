import joblib
import numpy as np
import matplotlib.pyplot as plt
import shap

# 1. Load artifacts from Phase 1
artifacts = joblib.load("outputs/01_artifacts.joblib")
model = artifacts["model"]
X_test = artifacts["X_test"]

# 2. Compute SHAP values using TreeExplainer
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# Handle 3D output from RandomForestClassifier (samples, features, classes) -> select class 1 (Approved)
if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

# 3. Global Explanation: Beeswarm Plot
plt.figure(figsize=(10, 6))
shap.plots.beeswarm(shap_values, max_display=12, show=False)
plt.title("SHAP Global Feature Impact (Class 1: Approved)", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/02_shap_beeswarm.png", dpi=150)
plt.close()
print("Saved outputs/02_shap_beeswarm.png")

# 4. Bias & Fairness Audit (Protected / Sensitive Attributes)
print("\n--- BIAS AUDIT (PHASE 2) ---")
cols = list(X_test.columns)

# Detect age and sex/marital status columns dynamically across German Credit CSV variants
age_col = next((c for c in ["age", "Age"] if c in cols), None)
status_col = next(
    (c for c in ["personal_status", "personal_status_sex", "status", "sex", "gender"] if c in cols),
    None
)

for col in [c for c in [age_col, status_col] if c is not None]:
    idx = cols.index(col)
    mean_abs_shap = np.abs(shap_values.values[:, idx]).mean()
    print(f"Mean absolute SHAP impact for '{col}': {mean_abs_shap:.4f}")

# 5. Local Explanation: Waterfall Plot for the first rejected applicant
y_pred = model.predict(X_test)
rejected_indices = np.where(y_pred == 0)[0]

if len(rejected_indices) > 0:
    sample_idx = rejected_indices[0]
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[sample_idx], max_display=10, show=False)
    plt.title(f"SHAP Local Explanation - Rejected Applicant (Test Index {sample_idx})", fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/02_shap_waterfall.png", dpi=150)
    plt.close()
    print(f"Saved outputs/02_shap_waterfall.png (Applicant index: {sample_idx})")