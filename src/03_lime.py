import warnings
import joblib
import numpy as np
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load artifacts from Phase 1
artifacts = joblib.load("outputs/01_artifacts.joblib")
model = artifacts["model"]
X_train = artifacts["X_train"]
X_test = artifacts["X_test"]
cat_cols = artifacts["cat_cols"]

feature_names = list(X_train.columns)
categorical_indices = [feature_names.index(col) for col in cat_cols]

# Select the first rejected applicant in X_test (matches Applicant index 13 from Phase 2)
y_pred = model.predict(X_test)
rejected_indices = np.where(y_pred == 0)[0]
client_idx = int(rejected_indices[0])
instance = X_test.iloc[client_idx].values

# Wrapper to keep feature names intact when LIME passes NumPy arrays to Random Forest
def predict_fn(data_array):
    import pandas as pd
    df_temp = pd.DataFrame(data_array, columns=feature_names)
    return model.predict_proba(df_temp)

# 2. Initialize LIME Tabular Explainer
explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=feature_names,
    class_names=["Rejected (0)", "Approved (1)"],
    categorical_features=categorical_indices,
    mode="classification",
    random_state=42
)

# 3. Local Explanation for the rejected applicant
exp = explainer.explain_instance(
    data_row=instance,
    predict_fn=predict_fn,
    num_features=10
)

print(f"\n--- LIME LOCAL EXPLANATION (Applicant Test Index {client_idx}) ---")
for feature, weight in exp.as_list():
    print(f"{feature:35s} : {weight:+.4f}")

fig = exp.as_pyplot_figure()
plt.title(f"LIME Local Explanation - Rejected Applicant (Test Index {client_idx})", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/03_lime_explanation.png", dpi=150)
plt.close()
print("\nSaved outputs/03_lime_explanation.png")

# 4. Stability / Perturbation Audit (Running LIME 3 times with different seeds)
print("\n--- LIME STABILITY AUDIT (3 RUNS ON SAME APPLICANT) ---")
for run in range(1, 4):
    exp_run = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_fn,
        num_features=3
    )
    top_3 = [f"{feat} ({w:+.3f})" for feat, w in exp_run.as_list()]
    print(f"Run {run} Top-3: " + " | ".join(top_3))