# Machine Learning Process Documentation

**Project:** Employee Analytics (IBM HR Attrition & Income)
**Author:** *[Your name]*
**Course:** *[Course code / title]*
**Date:** *[Submission date]*

*This document follows the ML process required for the assignment. Replace bracketed placeholders and paste numeric results from your executed notebooks (`02_Classification.ipynb`, `03_Regression.ipynb`) where indicated.*

---

## 1. Problem Definition

### 1.1 Business / research problem

Organizations lose money and continuity when employees leave unexpectedly. HR and leadership need to **anticipate attrition risk** and understand **how compensation relates** to employee attributes. This project uses a standard HR analytics dataset (IBM HR Employee Attrition) to practice an end-to-end ML workflow on realistic (synthetic) employee records.

### 1.2 Goals (task types)

| Task | Type | Target variable | Question answered |
|------|------|-----------------|-------------------|
| **A** | **Binary classification** | `Attrition` (Yes / No) | Which employees are more likely to leave? |
| **B** | **Regression** | `MonthlyIncome` | What monthly income is expected given employee and job features? |

*Clustering and reinforcement learning are not used in this project; the problems are framed as supervised learning.*

### 1.3 Success criteria (metrics)

**Classification (attrition)**
- **Accuracy** — overall share of correct predictions (misleading if classes are imbalanced).
- **Precision** — of predicted “will leave,” how many actually left (cost of false alarms).
- **Recall** — of those who actually left, how many we catch (cost of missing leavers).
- **F1-score** — harmonic mean of precision and recall; balances the two.
- **ROC-AUC** — quality of ranking / discrimination between classes across thresholds (assignment requirement). *[Compute on validation and test using `predict_proba` and `sklearn.metrics.roc_auc_score`; paste values below.]*

**Regression (monthly income)**
- **MSE** — average squared error (penalizes large errors heavily).
- **RMSE** — same as MSE but in the same units as income (dollars per month).
- **R²** — fraction of variance in income explained by the model.

**Operational success (interpretation)**
- Models should **generalize**: validation and **held-out test** metrics should be close (no large train–test gap).
- **Linear model coefficients** (Perceptron / Logistic Regression) support HR-facing explanations.

---

## 2. Data Collection

### 2.1 Source

- **Primary source:** Public dataset **IBM HR Analytics Employee Attrition** on Kaggle:
  [https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- **Local path in this repository:** `data/raw/employee_data.csv`
- **Ingestion:** Automated download is supported via `scripts/download_kaggle_data.py` (Kaggle API token or legacy credentials).

### 2.2 Representativeness

The data is **fictional** but structured like real HR exports (demographics, job role, satisfaction scores, tenure, pay). It supports learning the ML process; **external validity** to any real company is limited. Sample size is **N = 1,470** employees (fixed by the publisher).

---

## 3. Data Exploration and Preparation

### 3.1 Exploratory Data Analysis (EDA)

**Artifact:** `notebooks/01_EDA.ipynb`

- **Structure (actual run):**
  - Shape: **(1470, 35)**
  - Dtypes: **26 int64**, **9 categorical/string**
  - Missing values: **0 total** (all columns complete)
- **Descriptive statistics (key columns):**
  - `Age`: mean **36.924**, std **9.135**, median **36**, min **18**, max **60**
  - `MonthlyIncome`: mean **6502.931**, std **4707.957**, median **4919**, min **1009**, max **19999**
- **Distributions:**
  - Attrition class counts: **No = 1233**, **Yes = 237** (Yes rate: **16.12%**)
  - Relationship example: `corr(Age, MonthlyIncome) = 0.497855` (moderate positive trend)
- **Segmentation (Attrition rate by `JobRole`):**
  - Sales Representative: **39.76%**
  - Laboratory Technician: **23.94%**
  - Human Resources: **23.08%**
  - Sales Executive: **17.48%**
  - Research Scientist: **16.10%**
  - Manufacturing Director: **6.90%**
  - Healthcare Representative: **6.87%**
  - Manager: **4.90%**
  - Research Director: **2.50%**
- **Similar breakdowns:**
  - `OverTime`: Yes **30.53%**, No **10.44%**
  - `Department`: Sales **20.63%**, Human Resources **19.05%**, R&D **13.84%**
  - `BusinessTravel`: Travel_Frequently **24.91%**, Travel_Rarely **14.96%**, Non-Travel **8.00%**
  - `MaritalStatus`: Single **25.53%**, Married **12.48%**, Divorced **10.09%**
- **Multicollinearity / relationships (from numeric correlation matrix):**
  - `MonthlyIncome` vs `JobLevel`: **0.9503**
  - `JobLevel` vs `TotalWorkingYears`: **0.7822**
  - `PercentSalaryHike` vs `PerformanceRating`: **0.7736**
  - `TotalWorkingYears` vs `MonthlyIncome`: **0.7729**
  - `YearsWithCurrManager` vs `YearsAtCompany`: **0.7692**
- **Plots:** Matplotlib / Seaborn were used throughout; Plotly bar chart is included as optional interactive view.

*Brief takeaway:* EDA confirms strong class imbalance for attrition, mixed data types, and several highly correlated tenure/level/pay features, supporting pipeline-based preprocessing and careful evaluation choices.

### 3.2 Data cleaning

**Implementation:** `scripts/preprocessing.py` (`clean_data`, loaders)

- **Duplicate rows:** **0** removed in this dataset.
- **Identifier column:** `EmployeeNumber` is dropped by `clean_data` (present in raw data, absent after cleaning).
- **Constant columns removed automatically:** `EmployeeCount`, `Over18`, `StandardHours`.
- **Missing values strategy:** handled in-model via imputation, not row dropping:
  - numeric: `SimpleImputer(strategy="median")`
  - categorical: `SimpleImputer(strategy="most_frequent")`
- **Invalid regression targets:** `MonthlyIncome` is coerced with `pd.to_numeric(errors="coerce")`; invalid-target rows are dropped in `prepare_regression_xy`.
  - Actual dropped rows in this dataset: **0**

*Outliers:* No aggressive univariate outlier removal is applied in code (document here if you add IQR or cap rules and justify for HR context).

### 3.3 Feature engineering

- **Categorical variables:** one-hot encoding via `OneHotEncoder(handle_unknown="ignore")` inside a `ColumnTransformer`.
- **Numeric variables:** median imputation followed by `StandardScaler`.
- **Actual feature groups used (post-cleaning, classification setup):**
  - Numeric features: **23**
  - Categorical features: **7** (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`)
- **Optional extensions:** not added in current code (no explicit interaction terms, tenure-ratio features, or rare-category grouping).

### 3.4 Data splitting

**Proportions (current implementation):** **80% train / 20% test** (no validation split by default)

**Implementation:** `train_val_test_split_xy` in `scripts/preprocessing.py`

- **Classification:** stratified split on `Attrition` so each split preserves class proportions.
- **Regression:** random split (no stratification on continuous income).

**Actual split sizes from executed code:**
- **Classification:** `1176` train / `294` test (validation output is empty by default)
  - Train class counts: `{0: 986, 1: 190}`
  - Test class counts: `{0: 247, 1: 47}`
  - Attrition rate preserved: train **16.16%**, test **15.99%**
- **Regression:** `1176` train / `294` test (random split; no stratification)

**Protocol (recommended with this split):**
- **Train:** fit preprocessors and models on training set only.
- **Model comparison/tuning:** use cross-validation on train (or create a separate validation split when needed).
- **Test:** final generalization estimate, used once after model choices are fixed.

---

## 4. Algorithm Selection

### 4.1 Problem–algorithm mapping

Both tasks are **supervised**.

| Task | Models selected | Rationale |
|------|-----------------|-----------|
| **Classification** | **Logistic Regression** | Linear decision boundary, fast, interpretable coefficients in transformed space; strong baseline with regularization-friendly setup. |
| **Classification** | **Perceptron (calibrated)** | Fast linear baseline; works well with scaled + one-hot encoded features; provides probabilities via calibration. |
| **Regression** | **Linear Regression** | Interpretable baseline for continuous target. |
| **Regression** | **Random Forest Regressor** | Captures nonlinearities between job level, tenure, role, and income. |

---

## 5. Model Development and Training

### 5.1 Design

- **Pipelines:** Each model is a `sklearn.pipeline.Pipeline`: **preprocessing** (`ColumnTransformer`) + **estimator** (classifier or regressor).
- **Leakage control:** Preprocessing is **fit only on training data**; validation and test are **transformed** with the training-fitted transformers (inside each pipeline’s `fit`).

### 5.2 Training

**Notebooks:**
- `notebooks/02_Classification.ipynb` — logistic regression & random forest classifiers.
- `notebooks/03_Regression.ipynb` — linear regression & random forest regressor.

**Scripts (reusable functions):**
- `scripts/train_classification.py`
- `scripts/train_regression.py`

**Hyperparameters (baseline):**
- Logistic regression: `max_iter` set for convergence; `class_weight='balanced'` for attrition to mitigate imbalance.
- Random forests: e.g., number of trees and depth defaults from code—*[list exact values from your notebooks / sklearn defaults]*.

**Saved artifacts:** `models/*.pkl` via `joblib` (paths listed in `README.md`).

---

## 6. Model Evaluation and Hyperparameter Tuning

### 6.1 Validation-phase evaluation

Current splitting is **80/20 train-test** with no explicit validation set by default, so model comparison is done with **5-fold cross-validation on the training split only**.

**Classification metrics reported in code:** accuracy, precision, recall, F1.

**Assignment-required addition — ROC-AUC:** included below using fold-wise probabilities (`predict_proba`) during CV.

| Model | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
|-------|----------------|---------------|------------|--------|-------------|
| Logistic Regression | 0.7534 | 0.3721 | 0.7368 | 0.4925 | 0.8273 |
| Perceptron (calibrated) | (update) | (update) | (update) | (update) | (update) |

**Regression metrics (validation):** MSE, RMSE, R²

| Model | Val MSE | Val RMSE | Val R² |
|-------|---------|----------|--------|
| Linear Regression | 1,331,135.4345 | 1,151.2932 | 0.9386 |
| Random Forest | 1,072,399.5008 | 1,030.6509 | 0.9504 |

### 6.2 Test-phase evaluation (generalization)

Same metrics on the **held-out 20% test** set (report after validation choices are final):

**Classification (test)**

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|-------|---------------|----------------|-------------|---------|--------------|
| Logistic Regression | 0.7517 | 0.3488 | 0.6383 | 0.4511 | 0.8032 |
| Perceptron (calibrated) | (update) | (update) | (update) | (update) | (update) |

**Regression (test)**

| Model | Test MSE | Test RMSE | Test R² |
|-------|----------|-----------|---------|
| Linear Regression | 1,364,601.4627 | 1,168.1616 | 0.9376 |
| Random Forest | 1,216,344.8344 | 1,102.8802 | 0.9443 |

### 6.3 Clustering metrics (assignment rubric)

This project focuses on **supervised** classification and regression. **Silhouette score** and **Dunn index** apply to **clustering** quality.

**Status:** **N/A** (no clustering experiment was run). If employee segmentation with K-Means (or another clustering algorithm) is added, Silhouette and Dunn index will be reported on scaled feature space.

### 6.4 Underfitting / overfitting

**How to diagnose:** Compare **training** vs CV-validation vs **test** performance.

- **Overfitting:** Training metrics much better than validation/test (especially forest with unconstrained depth).
- **Underfitting:** Poor performance on **all** splits (train, CV, test).

**Observed behavior from executed runs:**
- **Classification:**
  - Logistic Regression: train F1 **0.5419** vs test F1 **0.4511** -> moderate generalization gap.
  - Perceptron: evaluate train vs test metrics and adjust decision threshold for recall/precision tradeoff.
- **Regression:**
  - Linear Regression: train R² **0.9460** vs test R² **0.9376** -> stable generalization.
  - Random Forest: train R² **0.9935** vs test R² **0.9443** -> some overfitting, though still best test error.

### 6.5 Hyperparameter tuning (Grid Search, Random Search, Bayesian optimization)

**Current baseline:** Models use fixed hyperparameters:
- Logistic Regression: `max_iter=2000`, `class_weight='balanced'`, `random_state=42`
- RandomForestClassifier: `n_estimators=200`, `max_depth=None`, `class_weight='balanced'`, `random_state=42`
- RandomForestRegressor: `n_estimators=200`, `max_depth=None`, `random_state=42`

For full alignment with the assignment, document **at least one** tuning approach you applied or plan to apply on the **training** set with **validation** scoring (never tuning on the test set):

| Method | Role | Example search space |
|--------|------|----------------------|
| **Grid Search** | Exhaustive small grids | `RandomForestClassifier(max_depth=[None,10,20], n_estimators=[100,200])` |
| **Random Search** | Sampled configurations | Same parameters with `RandomizedSearchCV`, `n_iter=20` |
| **Bayesian optimization** | Sequential model-based search | e.g. **Optuna** or **scikit-optimize** on a small budget of trials |

*Describe what you implemented:* **No hyperparameter search (Grid/Random/Bayesian) has been executed yet in this version; results above are baseline model settings.**

*Next step for assignment alignment:* run `GridSearchCV` or `RandomizedSearchCV` on the training split only, select by CV ROC-AUC (classification) / CV RMSE (regression), then report final test metrics once.

### 6.6 Interpreting linear models

For linear models (Logistic Regression / Perceptron), interpretability can use absolute coefficient magnitude on the transformed features (after one-hot encoding).

**Top features from executed models:**
- **Attrition (RandomForestClassifier):** `MonthlyIncome`, `Age`, `TotalWorkingYears`, `DailyRate`, `YearsAtCompany` were the strongest contributors among transformed features.
- **MonthlyIncome (RandomForestRegressor):** `JobLevel` dominated by a large margin, followed by `JobRole_Research Director`, `TotalWorkingYears`, `JobRole_Manager`, and `DailyRate`.

---

## 8. Model Testing and Deployment

### 8.1 Final testing

The **test set** (20%) is used for the **final** reported metrics in Section 6.2, using the **same** metric definitions as on validation. No further model selection should be driven by the test set.

### 8.2 Deployment approach (Flask / FastAPI / Streamlit)

**Current state:** Models are saved as `.pkl` files suitable for loading with `joblib` in a small service or app.

**Recommended minimal design:**
- **Streamlit** or **FastAPI** app loads `models/perceptron_attrition.pkl` (or chosen production model), accepts a row of employee features (form or JSON), runs `pipeline.predict` / `predict_proba`, returns prediction + optional SHAP later.
- **Flask** is equally valid for a simple REST endpoint.


*If deployment is out of scope for the course, state that explicitly and describe the **intended** integration steps.*

---

## 10. Monitoring and Maintenance

*(Assignment note: full production monitoring may be optional.)*

- **Post-deployment:** Track **latency** (p95 response time), **error rate**, and **prediction drift** (input distributions vs training).
- **Data drift:** Retrain when HR policies or workforce composition change materially.
- **Feedback loop:** Collect HR feedback on false positives (flagged attrition risk) to refine labels and features.

*For this academic project, monitoring is **conceptual** unless you implement logging in a deployed app.*

---

## 11. Documentation and Reporting

### 11.1 Code deliverables

| Component | Location |
|-----------|----------|
| EDA | `notebooks/01_EDA.ipynb` |
| Classification | `notebooks/02_Classification.ipynb` |
| Regression | `notebooks/03_Regression.ipynb` |
| Preprocessing & splits | `scripts/preprocessing.py` |
| Training helpers | `scripts/train_classification.py`, `scripts/train_regression.py` |
| Data download | `scripts/download_kaggle_data.py` |
| Dependencies | `requirements.txt` |
| Run instructions | `README.md` |

### 11.2 Submission checklist (Google Classroom)

- [ ] **Runnable code** (notebooks execute with `data/raw/employee_data.csv`).
- [ ] **This process document** (export this file to **PDF** if the instructor requires PDF).
- [ ] **PowerPoint** with process steps and **figures** copied from EDA and evaluation notebooks.
- [ ] Fill all *paste* / *[bracketed]* sections with **your actual numbers** and short interpretations.

---

## References

- IBM HR Analytics Employee Attrition dataset (Kaggle).
- Pedregosa et al., scikit-learn: Machine Learning in Python, *JMLR* 12 (2011).
- Course ML process handout (problem definition through documentation).
