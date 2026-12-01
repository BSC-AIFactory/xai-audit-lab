# 🔍 XAI Audit Lab: Black-Box Model Auditing in Credit Scoring

A hands-on, **4-phase** technical lab designed to teach students how to audit *Machine Learning* models. Throughout this lab, students progress from evaluating an opaque model with traditional metrics to uncovering hidden demographic biases, comparing local explanation techniques (**SHAP** vs. **LIME**), and generating actionable recommendations using **counterfactuals** (*Algorithmic Recourse*).

## 📁 Project Structure

```text
xai-audit-lab/
├── data/
│   └── german_credit.csv          # Local dataset (South German Credit / UCI-Kaggle)
├── outputs/                       # Generated artifacts and plots (git-ignored)
│   ├── 01_artifacts.joblib
│   ├── 02_shap_beeswarm.png
│   ├── 02_shap_waterfall.png
│   └── 03_lime_explanation.png
├── src/
│   ├── 01_blackbox.py             # Phase 1: Black-box training & traditional metrics
│   ├── 02_shap.py                 # Phase 2: Global/local SHAP & bias auditing
│   ├── 03_lime.py                 # Phase 3: Local LIME explanations & stability audit
│   └── 04_counterfactuals.py      # Phase 4: Actionable counterfactual search
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify the local dataset

Ensure the `data/german_credit.csv` file is present (1,000 records and 21 columns, including `status`, `duration`, `amount`, `age`, `personal_status_sex`, and the target column `credit_risk`).

## 🚀 Step-by-Step Execution Guide

### Phase 1: The Black-Box Model & The Metric Trap (`01_blackbox.py`)

Trains a `RandomForestClassifier` on the encoded features and evaluates its performance using traditional classification metrics.

```bash
python src/01_blackbox.py
```

### Phase 2: Global Auditing & Bias Detection with SHAP (`02_shap.py`)

Computes exact Shapley values (`TreeExplainer`) to understand which features drive the model globally and quantifies the direct impact of protected attributes.

```bash
python src/02_shap.py
```

### Phase 3: Local Explanations & Stability Audit with LIME (`03_lime.py`)

Audits the exact same rejected applicant (**Test Index 13**) using a local linear surrogate model and tests LIME's robustness across 3 consecutive runs.

```bash
python src/03_lime.py
```


### Phase 4: Actionable Explainability & Counterfactuals (`04_counterfactuals.py`)

Searches for the minimal modification over **mutable features** (`duration` and `amount`) required for **Applicant Index 13** to cross the approval threshold ($\ge 50\%$), while keeping immutable or protected attributes (`age = 23`, `personal_status_sex = 3`) strictly untouched.

```bash
python src/04_counterfactuals.py
```

## 📝 Discussion Questions for the Audit Report

1. **Metrics vs. Business Risk:** If an executive board only reviewed *Accuracy*  and *F1-Score*, what hidden financial risk would the bank take on by deploying this model into production?
2. **Regulatory Compliance (EU AI Act):** Credit scoring is classified as a **high-risk** AI system. Is it legally acceptable for `personal_status_sex` to have a mean impact of ±1.21%? Would simply dropping this column from the dataset guarantee a bias-free model?
3. **SHAP vs. LIME in Audits:** Under what scenarios would you choose SHAP over LIME, and vice versa? Justify your answer in terms of determinism, computational cost, and rule interpretability.
4. **Ethics in Counterfactuals:** Why does the Phase 4 algorithm lock `age` and `personal_status_sex` when searching for recourse options? What would happen if a lender offered counterfactual explanations based on immutable attributes?