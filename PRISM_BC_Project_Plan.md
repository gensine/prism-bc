# PRISM-BC: Complete Project Plan
### Personalized Treatment Selection for HR+/HER2⁻ Breast Cancer
**Individualized Treatment Effects via Causal Machine Learning**  
*SRM Institute of Science and Technology*

---

## Project Overview

PRISM-BC is an end-to-end causal machine learning pipeline that predicts **which treatment works best for a specific HR+/HER2⁻ breast cancer patient** — not for the average patient. It uses observational clinical data (METABRIC + TCGA-BRCA) to estimate Individualized Treatment Effects (ITEs) across three competing therapies: Endocrine, Chemotherapy, and Combined.

---

## Current Status

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | Dataset Acquisition | ✅ Done |
| Phase 2 | Preprocessing & Feature Engineering | Next |
| Phase 3 | Causal Inference Engine | Pending |
| Phase 4 | Interpretability (SHAP) | 🔲 Pending |
| Phase 5 | Clinical Output Generation | 🔲 Pending |
| Phase 6 | Validation & Benchmarking | 🔲 Pending |
| Phase 7 | Dashboard / Demo App | 🔲 Pending |

---

## What We Have So Far

### Datasets
- `brca_metabric_clinical_data.tsv` — 2,509 patients, 39 columns
- `clinical_project-tcga-brca.tsv` — 1,098 patients, 201 columns

### Phase 2 Output Files
- `prism_bc_processed.csv` — merged, cleaned dataset (2,115 patients × 11 features)
- `X.npy` — feature matrix (2115 × 11)
- `T.npy` — treatment vector (0=Endocrine, 1=Chemo, 2=Combined)
- `Y.npy` — survival outcome in months
- `E.npy` — event flag (1=deceased, 0=alive)

### Feature Columns in X
| Feature | Description | Source |
|---------|-------------|--------|
| `age` | Age at diagnosis (years) | Both |
| `grade_num` | Histologic grade (1–3) | METABRIC |
| `stage_num` | Tumor stage (1–4) | Both |
| `tumor_size` | Tumor size (mm) | METABRIC |
| `lymph_nodes_positive` | Positive lymph nodes | METABRIC |
| `er_pos` | ER status (binary) | METABRIC |
| `pr_pos` | PR status (binary) | METABRIC |
| `her2_pos` | HER2 status (binary) | METABRIC |
| `pam50_encoded` | PAM50 subtype (0–5) | METABRIC |
| `npi_score` | Nottingham Prognostic Index | METABRIC |
| `mutation_count` | Total mutation count | METABRIC |

### Treatment Distribution
| Treatment | Code | Count | % |
|-----------|------|-------|---|
| Endocrine Therapy | 0 | 1,446 | 68.4% |
| Chemotherapy | 1 | 252 | 11.9% |
| Combined (Chemo + Hormone) | 2 | 417 | 19.7% |

---

## Phase 3: Causal Inference Engine

> **Goal:** Estimate how much each treatment changes survival for each individual patient (Individualized Treatment Effects / ITEs)

### 3.1 Why Causal Inference and Not Just ML?

Standard ML predicts outcomes but cannot answer: *"Would this patient survive longer if we switched from Endocrine to Chemo?"* Causal inference separates correlation from causation in observational data.

### 3.2 Steps to Complete

#### Step 3.1 — Install Required Libraries
```bash
pip install econml lightgbm shap lifelines scikit-learn
```

#### Step 3.2 — Propensity Model m(X)
- **What it does:** Models why each patient received their treatment — captures real-world bias (e.g., doctors giving chemo to younger patients)
- **Model used:** LightGBM Classifier
- **Input:** Feature matrix X
- **Output:** P(T=k | X) — probability of each treatment for each patient
- **Why needed:** Without this, ITE estimates are biased by confounders

```python
from lightgbm import LGBMClassifier
propensity_model = LGBMClassifier(n_estimators=200, learning_rate=0.05)
propensity_model.fit(X_train, T_train)
propensity_scores = propensity_model.predict_proba(X)  # shape: (n, 3)
```

#### Step 3.3 — Outcome Model e(X)
- **What it does:** Predicts expected survival ignoring which treatment was given
- **Model used:** LightGBM Regressor
- **Input:** Feature matrix X
- **Output:** E[Y | X] — baseline survival prediction

```python
from lightgbm import LGBMRegressor
outcome_model = LGBMRegressor(n_estimators=200, learning_rate=0.05)
outcome_model.fit(X_train, Y_train)
```

#### Step 3.4 — R-Learning (Doubly Robust Estimation)
- **What it does:** Combines propensity + outcome models using the R-Learner algorithm to isolate the pure causal treatment effect
- **Why doubly robust:** If either the propensity model OR outcome model is slightly wrong, the ITE estimate is still valid
- **Library:** EconML

```python
from econml.metalearners import RLearner
rlearner = RLearner(
    outcome_model=LGBMRegressor(),
    propensity_model=LGBMClassifier()
)
rlearner.fit(Y, T, X=X)
ITEs_rlearner = rlearner.effect(X)  # shape: (n, n_treatments)
```

#### Step 3.5 — Causal Forest (GRF — Generalized Random Forest)
- **What it does:** Grows trees that maximize treatment effect heterogeneity — finds subgroups that respond differently to treatments
- **Key settings:** `honest=True` (separate samples for splitting and estimation — prevents overfitting)
- **Output:** Per-patient ITE + 95% confidence interval

```python
from econml.grf import CausalForest
cf = CausalForest(n_estimators=200, honest=True, n_jobs=-1)
cf.fit(X, T, Y)
ITEs_forest = cf.predict(X)
lower, upper = cf.predict_interval(X, alpha=0.05)  # 95% CI
```

#### Step 3.6 — IPW Bias Correction (Inverse Probability Weighting)
- **What it does:** Reweights patients so that the dataset mimics a randomized trial
- **Formula:** `weight = 1 / P(T=observed | X)`
- **Effect:** Patients who got an unlikely treatment for their profile get higher weight

```python
# Get weight for each patient's actual treatment
weights = np.array([
    1.0 / propensity_scores[i, T[i]] for i in range(len(T))
])
weights = np.clip(weights, 0, 10)  # clip extreme weights
```

#### Step 3.7 — Train/Test Split (Cross-Fitting)
- Use **5-fold cross-fitting** so that nuisance models (propensity + outcome) are never trained on the same data used for ITE estimation
- This is built into EconML's R-Learner automatically

```python
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True, random_state=42)
```

#### Step 3.8 — Combine ITEs → Treatment Ranking per Patient
- For each patient, compare ITEs across treatments
- Rank treatments: highest ITE = most beneficial

```python
# For each patient: which treatment gives best ITE?
best_treatment = np.argmax(ITEs, axis=1)
# Map back to labels
treatment_labels = {0: 'Endocrine', 1: 'Chemo', 2: 'Combined'}
```

### 3.3 Files to Create in Phase 3
| File | Description |
|------|-------------|
| `phase3_propensity.py` | Train and save propensity model |
| `phase3_outcome.py` | Train and save outcome model |
| `phase3_rlearner.py` | R-Learning ITE estimation |
| `phase3_causal_forest.py` | Causal Forest + confidence intervals |
| `ITEs.npy` | Saved ITE matrix (n × 3) |
| `treatment_rankings.csv` | Per-patient ranked treatment output |

---

## Phase 4: Interpretability (SHAP)

> **Goal:** Explain *why* PRISM-BC recommends a specific treatment for each patient

### 4.1 What SHAP Does
SHAP (SHapley Additive exPlanations) assigns each feature a contribution score to the model's prediction. For PRISM-BC it answers: *"Why does this patient benefit more from Chemo than Endocrine? → Because Ki-67 is high and she is Luminal B."*

### 4.2 Steps to Complete

#### Step 4.1 — Global Feature Importance
Shows which features drive treatment effect predictions across all patients.

```python
import shap
explainer = shap.TreeExplainer(outcome_model)
shap_values = explainer.shap_values(X)

# Summary plot — top features across all patients
shap.summary_plot(shap_values, X, feature_names=FEATURE_COLS)
```

#### Step 4.2 — Per-Patient Waterfall Plot
Shows which features pushed the ITE up or down for a single patient.

```python
# For patient index 42
shap.plots.waterfall(shap_values[42])
```

#### Step 4.3 — Treatment-Specific SHAP
Run SHAP separately for each treatment arm to see which features matter for each treatment.

#### Step 4.4 — Subgroup Fairness Audit
Check if ITE estimates are fair across patient subgroups:
- Age groups: <50, 50–65, >65
- Stage groups: I, II, III, IV
- PAM50 subtypes: LumA vs LumB

```python
# Example: mean ITE by age group
final_df['age_group'] = pd.cut(final_df['age'], bins=[0,50,65,100])
final_df.groupby('age_group')['ITE_best'].mean()
```

### 4.3 Files to Create in Phase 4
| File | Description |
|------|-------------|
| `phase4_shap.py` | All SHAP computations |
| `shap_global.png` | Global feature importance plot |
| `shap_patient_waterfall.png` | Example per-patient explanation |
| `fairness_audit.csv` | ITE parity across subgroups |

---

## Phase 5: Clinical Output Generation

> **Goal:** Produce a readable, clinically useful output report for each patient

### 5.1 What the Output Looks Like

```
════════════════════════════════════════════════
PRISM-BC Clinical Decision Report
Patient ID: MB-0042
════════════════════════════════════════════════
Patient Profile:
  Age: 58 | Stage: II | Grade: 3
  ER+, PR+, HER2- | Luminal B | Ki-67: High

TREATMENT RECOMMENDATIONS:
  Rank 1 → Combined (Chemo + Hormone)
           Predicted survival gain: +9.2 months
           95% CI: [7.1 – 11.3 months]

  Rank 2 → Endocrine Therapy
           Predicted survival gain: +4.8 months
           95% CI: [3.2 – 6.4 months]

  Rank 3 → Chemotherapy Alone
           Predicted survival gain: +1.3 months
           95% CI: [-0.4 – 3.0 months]  ← not significant

Top Factors Driving Recommendation (SHAP):
  ↑ High grade (3)         → strongly favors Combined
  ↑ Luminal B subtype      → favors Combined
  ↓ Low lymph node count   → slightly against Chemo alone
════════════════════════════════════════════════
```

### 5.2 Steps to Complete

#### Step 5.1 — Build report generator function
```python
def generate_patient_report(patient_idx, X, T, ITEs, CIs, shap_vals, feature_names):
    ...
```

#### Step 5.2 — Batch generate reports for all patients
Save as CSV with one row per patient showing ranked treatments + ITEs.

#### Step 5.3 — Optional: Simple web UI with Streamlit
```bash
pip install streamlit
streamlit run app.py
```
UI inputs: age, stage, grade, ER/PR/HER2 status
UI output: ranked treatments + SHAP waterfall plot

### 5.3 Files to Create in Phase 5
| File | Description |
|------|-------------|
| `phase5_report_generator.py` | Per-patient report function |
| `treatment_rankings_final.csv` | All patients with ranked treatments |
| `app.py` | Streamlit demo app |

---

## Phase 6: Validation & Benchmarking

> **Goal:** Prove that PRISM-BC works better than random assignment and existing tools

### 6.1 Metrics to Compute

| Metric | What it Measures | Tool |
|--------|-----------------|------|
| C-statistic (concordance index) | Survival prediction accuracy | `lifelines` |
| AUUC (Area Under Uplift Curve) | Quality of treatment ranking | `scikit-uplift` |
| Qini coefficient | ITE discrimination ability | `scikit-uplift` |
| Calibration curve | Are confidence intervals accurate? | `sklearn` |
| Subgroup C-stat | Performance across age/stage groups | `lifelines` |

### 6.2 Benchmarking vs Oncotype DX
- Oncotype DX gives a recurrence score (0–100) but does NOT rank treatments
- Compare: Does PRISM-BC ITE correlate with Oncotype DX risk score?
- Patients with high Oncotype DX score should show higher ITE for Chemo

```python
from lifelines.utils import concordance_index
c_stat = concordance_index(Y_test, predicted_survival, E_test)
print(f"C-statistic: {c_stat:.3f}")   # target: > 0.65
```

### 6.3 Uplift Curve Evaluation
```python
from sklift.metrics import uplift_auc_score
auuc = uplift_auc_score(Y_test, ITEs_test, T_test)
print(f"AUUC: {auuc:.3f}")   # target: > 0.55 (0.5 = random)
```

### 6.4 Files to Create in Phase 6
| File | Description |
|------|-------------|
| `phase6_validation.py` | All evaluation metrics |
| `results_summary.csv` | Performance table |
| `uplift_curve.png` | Uplift curve plot |
| `calibration_curve.png` | Calibration plot |

---

## Phase 7: Demo App (Optional but Recommended)

> **Goal:** A simple interactive UI clinicians can use to test the model

### 7.1 Streamlit App Features
- Input form: age, stage, grade, ER/PR/HER2 status, PAM50 subtype
- Output: ranked treatment table + survival gain + SHAP waterfall
- Works locally with `streamlit run app.py`

### 7.2 Alternative: Jupyter Notebook Demo
- Interactive notebook with widgets (ipywidgets)
- Good for academic/research presentation

---

## Complete File Structure

```
prism-bc/
│
├── data/
│   ├── brca_metabric_clinical_data.tsv       ✅ downloaded
│   ├── clinical_project-tcga-brca.tsv        ✅ downloaded
│   ├── prism_bc_processed.csv                ✅ created (Phase 2)
│   ├── X.npy                                 ✅ created (Phase 2)
│   ├── T.npy                                 ✅ created (Phase 2)
│   ├── Y.npy                                 ✅ created (Phase 2)
│   └── E.npy                                 ✅ created (Phase 2)
│
├── phase2_preprocessing/
│   └── prism_bc_phase2.py                    ✅ done
│
├── phase3_causal/
│   ├── phase3_propensity.py                  🔲 next
│   ├── phase3_outcome.py                     🔲 next
│   ├── phase3_rlearner.py                    🔲 next
│   ├── phase3_causal_forest.py               🔲 next
│   ├── ITEs.npy                              🔲 output
│   └── treatment_rankings.csv               🔲 output
│
├── phase4_interpretability/
│   ├── phase4_shap.py                        🔲 pending
│   ├── shap_global.png                       🔲 output
│   ├── shap_patient_waterfall.png            🔲 output
│   └── fairness_audit.csv                   🔲 output
│
├── phase5_output/
│   ├── phase5_report_generator.py            🔲 pending
│   ├── treatment_rankings_final.csv         🔲 output
│   └── app.py                               🔲 pending
│
├── phase6_validation/
│   ├── phase6_validation.py                  🔲 pending
│   ├── results_summary.csv                  🔲 output
│   ├── uplift_curve.png                     🔲 output
│   └── calibration_curve.png               🔲 output
│
└── README.md                                 🔲 final write-up
```

---

## Libraries Required (Full List)

```bash
# Core ML
pip install pandas numpy scikit-learn lightgbm

# Causal Inference
pip install econml

# Survival Analysis
pip install lifelines

# Interpretability
pip install shap

# Uplift Metrics
pip install scikit-uplift

# App / Visualization
pip install streamlit matplotlib seaborn plotly
```

---

## Key Technical Concepts (Quick Reference)

| Term | Meaning |
|------|---------|
| **ITE** | Individualized Treatment Effect — how much a treatment helps *this specific patient* |
| **ATE** | Average Treatment Effect — how much a treatment helps *the average patient* (what RCTs measure) |
| **Propensity Score** | Probability that a patient received a specific treatment given their features |
| **R-Learner** | Meta-algorithm that uses residuals to isolate causal treatment effect |
| **Causal Forest** | Extension of random forests that maximizes treatment effect heterogeneity per leaf |
| **IPW** | Inverse Probability Weighting — reweights data to remove treatment selection bias |
| **SHAP** | Method to explain which features drove a specific prediction |
| **Honest Trees** | Trees where splitting and estimation use separate data samples — prevents overfitting |
| **Doubly Robust** | Estimate remains valid if either propensity OR outcome model is misspecified |
| **C-statistic** | Concordance index — measures survival prediction accuracy (0.5=random, 1.0=perfect) |
| **AUUC** | Area Under Uplift Curve — measures how well ITEs rank patients by treatment benefit |

---

## Target Performance Goals

| Metric | Minimum Target | Good Target |
|--------|---------------|-------------|
| C-statistic | > 0.60 | > 0.70 |
| AUUC | > 0.52 | > 0.60 |
| Qini coefficient | > 0.05 | > 0.15 |
| ITE CI coverage | > 90% | > 95% |

---

## Timeline Estimate

| Phase | Estimated Time |
|-------|---------------|
| Phase 3 — Causal Inference | 2–3 days |
| Phase 4 — SHAP | 1 day |
| Phase 5 — Clinical Output | 1 day |
| Phase 6 — Validation | 1–2 days |
| Phase 7 — App/Demo | 1–2 days |
| **Total** | **~1.5 weeks** |

---

*Generated for PRISM-BC project — SRM Institute of Science and Technology*  
*Team: Priya Saxena, Vaishnavi Mishra, Shyam Jaiswal*  
*Guided by: Dr. Kavitha V, Dr. Jayaraj R*
