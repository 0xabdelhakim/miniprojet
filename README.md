# Loan Approval Prediction — Machine Learning Mini-Project

**Author:** Abdelhakim LASRI

A complete academic machine learning project: binary classification of loan applications using a scikit-learn pipeline, with a Streamlit demo GUI.

---

## Project Objective

Predict whether a loan application will be **Approved** or **Rejected** based on applicant features including credit score, income, asset values, and employment status.

This is a supervised binary classification task built end-to-end: from raw data to a trained model artifact exposed through an interactive web app.

---

## Deliverables

| Artifact | Location |
|---|---|
| End-to-end notebook | `notebooks/loan_approval_end_to_end.ipynb` |
| Trained pipeline | `models/model_pipeline.joblib` |
| Feature schema | `models/feature_schema.json` |
| Streamlit GUI | `app/streamlit_app.py` |
| EDA figures | `outputs/figures/` |

---

## Technology Stack

- **Python 3.11+**
- **scikit-learn** — preprocessing pipeline, model training, evaluation
- **pandas / numpy** — data manipulation
- **matplotlib / seaborn** — visualisation
- **joblib** — model serialisation
- **Streamlit** — interactive GUI
- **Jupyter** — notebook environment

---

## Repository Layout

```text
ml-mini-project/
├── README.md
├── CLAUDE.md
├── requirements.txt
├── .gitignore
├── docs/                      # Project brief, specs, plan, checklist
├── .claude/agents/            # Agent instruction files
├── data/
│   ├── raw/                   # Place loan_approval_dataset.csv here
│   └── processed/
├── notebooks/
│   └── loan_approval_end_to_end.ipynb
├── src/
│   ├── config.py              # Paths, constants, feature lists
│   ├── data_loader.py
│   ├── preprocessing.py       # ColumnTransformer pipeline builder
│   ├── train.py               # Training entry point
│   ├── evaluate.py            # Metrics helpers
│   └── predict.py             # Inference helpers (used by GUI)
├── models/
│   ├── model_pipeline.joblib  # Generated after training
│   └── feature_schema.json   # Feature schema for the GUI
├── app/
│   └── streamlit_app.py
└── outputs/
    ├── figures/               # EDA and evaluation plots
    └── reports/               # metrics_summary.json
```

---

## Workflow

### 1. Set up the environment

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Obtain the dataset

**Option A — Kaggle (recommended):**
Download [`loan_approval_dataset.csv`](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)
and place it in `data/raw/`.

**Option B — Synthetic data (for development):**
```bash
python data/raw/generate_dataset.py
```
This generates 4,269 rows with the same schema as the Kaggle dataset.

### 3. Train the model

```bash
python -m src.train
```

This saves `models/model_pipeline.joblib` and `models/feature_schema.json`.

### 4. Run the notebook

```bash
jupyter notebook notebooks/loan_approval_end_to_end.ipynb
```

Or execute headlessly:
```bash
jupyter nbconvert --to notebook --execute \
  --output notebooks/loan_approval_end_to_end.ipynb \
  notebooks/loan_approval_end_to_end.ipynb
```

### 5. Launch the Streamlit GUI

```bash
streamlit run app/streamlit_app.py
```

---

## Features Used

| Type | Columns |
|---|---|
| Numeric | `cibil_score`, `income_annum`, `loan_amount`, `loan_term`, `residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`, `bank_asset_value` |
| Categorical | `education`, `self_employed` |
| Target | `loan_status` (Approved = 1, Rejected = 0) |

---

## Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline |
| Decision Tree | Interpretable, prone to overfit without pruning |
| **Random Forest** | **Selected** — best F1 and ROC-AUC |

The Random Forest is tuned with `GridSearchCV` (5-fold stratified CV) over `n_estimators`, `max_depth`, and `min_samples_split`.

---

## How to Demo

1. Launch `streamlit run app/streamlit_app.py`
2. **Single Prediction tab** — adjust the sliders and inputs, click Predict
3. **Batch CSV tab** — upload a CSV with the same feature columns, download results
4. **About tab** — explains the pipeline and model

---

## Possible Instructor Questions

**Why Random Forest?**
It consistently outperformed Logistic Regression and Decision Tree on F1 and ROC-AUC in fair comparison under identical train/test conditions.

**What is data leakage?**
Fitting the preprocessor (imputer, scaler) on the full dataset before splitting would leak test-set statistics into training. Here, all `.fit()` calls happen only on the training split inside the pipeline.

**Why use train/test split?**
To produce an honest estimate of generalisation performance. Evaluating on training data always overestimates accuracy.

**How does the GUI use the saved model?**
It loads `model_pipeline.joblib` which contains the complete preprocessing + classifier pipeline. Raw user input is passed directly to `pipeline.predict()` — no manual transformation is duplicated.

**What are the limitations?**
The synthetic dataset approximates real-world patterns but may not capture all distributional nuances. Real-world deployment would require drift monitoring and periodic retraining.
