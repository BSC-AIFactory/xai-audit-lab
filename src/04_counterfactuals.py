import joblib
import numpy as np
import pandas as pd

# 1. Load artifacts from Phase 1
artifacts = joblib.load("outputs/01_artifacts.joblib")
model = artifacts["model"]
X_test = artifacts["X_test"]

# Select the same rejected applicant from Phases 2 & 3 (Test Index 13)
y_pred = model.predict(X_test)
rejected_indices = np.where(y_pred == 0)[0]
client_idx = int(rejected_indices[0])

original_client = X_test.iloc[[client_idx]].copy()
orig_prob = model.predict_proba(original_client)[0, 1]

orig_duration = int(original_client["duration"].values[0])
orig_amount = float(original_client["amount"].values[0])
orig_age = int(original_client["age"].values[0])

print(f"--- COUNTERFACTUAL AUDIT (PHASE 4 - Applicant Test Index {client_idx}) ---")
print(f"Original Profile -> Duration: {orig_duration} months | Amount: {orig_amount:.0f} | Age: {orig_age}")
print(f"Original Approval Probability: {orig_prob:.2%} -> Decision: REJECTED (0)\n")

# 2. Search for minimal actionable changes on mutable features (duration & amount)
# Note: Immutable/protected features like 'age' and 'personal_status_sex' remain untouched.
print("Searching for minimal actionable counterfactuals (adjusting only 'duration' and 'amount')...")

counterfactuals = []

# Test shorter durations (from original down to 6 months in steps of 3) and amount reductions (0% to 40%)
for new_duration in range(orig_duration, 5, -3):
    for amount_factor in [1.0, 0.9, 0.8, 0.7, 0.6]:
        candidate = original_client.copy()
        new_amount = round(orig_amount * amount_factor, 0)
        candidate["duration"] = new_duration
        candidate["amount"] = new_amount

        new_prob = model.predict_proba(candidate)[0, 1]
        if new_prob >= 0.50:
            # Simple normalized distance metric to rank minimal changes
            dist = abs(orig_duration - new_duration) / orig_duration + abs(orig_amount - new_amount) / orig_amount
            counterfactuals.append({
                "duration": new_duration,
                "amount": new_amount,
                "prob": new_prob,
                "distance": dist
            })

# Sort by minimal effort (smallest relative change)
counterfactuals.sort(key=lambda x: x["distance"])

if counterfactuals:
    print("\nTop 3 Actionable Counterfactual Scenarios (Approved >= 50.0%):")
    for i, cf in enumerate(counterfactuals[:3], start=1):
        print(
            f"Option {i}: Reduce duration to {cf['duration']} months "
            f"& amount to {cf['amount']:.0f} -> New Approval Prob: {cf['prob']:.2%} (APPROVED)"
        )

    best = counterfactuals[0]
    print("\n--- CLIENT-FACING ACTIONABLE RECOMMENDATION (EU AI ACT / GDPR ART. 22) ---")
    print(
        f"Your credit application was initially declined (approval score: {orig_prob:.1%}) "
        f"primarily due to the requested repayment term ({orig_duration} months).\n"
        f"To qualify for approval ({best['prob']:.1%}), you can adjust your loan terms to "
        f"{best['duration']} months with an amount of {best['amount']:.0f} (keeping all personal attributes unchanged)."
    )
else:
    print("\nNo counterfactual found by modifying only 'duration' and 'amount' (structural account status changes required).")