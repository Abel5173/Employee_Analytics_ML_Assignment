# Employee Analytics ML Assignment

End-to-end machine learning workflows on the **IBM HR Analytics Employee Attrition** dataset (Kaggle): exploratory analysis, **attrition classification**, and **monthly income regression**.

## Dataset

The notebooks and `scripts/preprocessing.py` expect **`data/raw/employee_data.csv`**.

The data includes employee demographics, job attributes, satisfaction scores, and outcomes such as **Attrition** (Yes/No) and **MonthlyIncome**.

### Option A — Automated download (Kaggle API)

1. Install the client (included in `requirements.txt`): `pip install kaggle`
2. **Authenticate** (Kaggle shows one of these flows in **Settings → API**):

   **New API token (`KGAT_…`)** — what the site often shows in a modal now:

   ```bash
   export KAGGLE_API_TOKEN='KGAT_...'   # same shell where you run Python
   ```

   Or put the token alone on one line in `~/.kaggle/access_token` (no quotes).

   **Legacy `kaggle.json`:** download the token file from Kaggle and place it at `~/.kaggle/kaggle.json`, then `chmod 600 ~/.kaggle/kaggle.json` on Linux/macOS.

   **Legacy env vars:** `export KAGGLE_USERNAME=...` and `export KAGGLE_KEY=...` (values from `kaggle.json`).

3. From the project root, run:

```bash
python scripts/download_kaggle_data.py
```

Re-download and overwrite with: `python scripts/download_kaggle_data.py --force`

Dataset slug: `pavansubhasht/ibm-hr-analytics-attrition-dataset` ([Kaggle page](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)).

### Option B — Manual download

1. Download from [Kaggle — IBM HR Analytics Employee Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
2. Rename the CSV to **`employee_data.csv`** and put it in **`data/raw/`**.

Equivalent shell one-liner after unzip:

```bash
mv data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv data/raw/employee_data.csv
```

### Using the downloader from a notebook

```python
from scripts.download_kaggle_data import download_ibm_hr_dataset

download_ibm_hr_dataset()  # requires ~/.kaggle/kaggle.json
```

## Project layout

| Path | Purpose |
|------|---------|
| `notebooks/01_EDA.ipynb` | Exploratory data analysis and visual summaries |
| `notebooks/02_Classification.ipynb` | Preprocess, split, train (Logistic Regression, Random Forest), evaluate attrition models |
| `notebooks/03_Regression.ipynb` | Same pipeline for predicting **MonthlyIncome** (Linear Regression, Random Forest) |
| `scripts/preprocessing.py` | Load, clean, encode/scale via `ColumnTransformer`, train/val/test split |
| `scripts/train_classification.py` | Classification pipelines, metrics, save/load, feature importances |
| `scripts/train_regression.py` | Regression pipelines, MSE / RMSE / R², save/load, feature importances |
| `scripts/download_kaggle_data.py` | Download dataset from Kaggle into `data/raw/employee_data.csv` |
| `models/` | Default location for saved `.pkl` models (written by notebooks) |
| `reports/` | Add **ML_Process_Documentation.pdf** and **Presentation.pptx** for submission |

## Environment setup

```bash
cd Employee_Analytics_ML_Assignment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the notebooks

Start Jupyter from the **project root** (this folder) so paths resolve correctly:

```bash
jupyter notebook
```

Open `notebooks/01_EDA.ipynb`, then `02_Classification.ipynb`, then `03_Regression.ipynb`, and run all cells **after** placing `data/raw/employee_data.csv`.

If you prefer launching Jupyter from inside `notebooks/`, the first code cell in each notebook resolves the project root automatically.

## Running the training scripts

The notebooks are the primary workflow; the `scripts/` modules are imported there. You can also import them from your own driver scripts:

```python
from scripts.preprocessing import load_raw_data, prepare_classification_xy
```

Run Python with the project root on `PYTHONPATH` if needed:

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python -c "from scripts.preprocessing import load_raw_data; print(load_raw_data().shape)"
```

## Streamlit deployment (local)

A simple UI is provided to score attrition risk with the trained model artifact:

```bash
streamlit run streamlit_app.py
```

Requirements:
- `models/random_forest_attrition.pkl` exists (already produced in this project).

The app returns:
- predicted class (`Yes` / `No`)
- attrition probability (`predict_proba` for class `Yes`)

## Streamlit Community Cloud (online)

1. Push this project to a GitHub repository (public or private).
2. Confirm these files are committed:
   - `streamlit_app.py`
   - `requirements.txt`
   - `runtime.txt`
   - `models/random_forest_attrition.pkl`
3. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
4. Select your GitHub repo, branch, and set:
   - **Main file path:** `streamlit_app.py`
5. Click **Deploy**.

After deployment, Streamlit gives you a public URL that your teacher can open and test directly.

Note: the Streamlit app includes both:
- `Attrition (Classification)`
- `Monthly Income (Regression)` prediction

## Submission artifacts

- **Process write-up (Markdown):** `reports/ML_Process_Documentation.md` — answers the ML-process rubric; fill placeholders and paste notebook metrics, then export to **PDF** if your instructor requires a PDF.
- Replace the placeholders in `reports/` with your final **PDF** (if not exported from the Markdown) and **PowerPoint** presentation as required by your course.
- Saved models (optional for submission): `models/logistic_regression_attrition.pkl`, `models/random_forest_attrition.pkl`, `models/linear_regression_income.pkl`, `models/random_forest_income.pkl` (paths used in the notebooks).
