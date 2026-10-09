# Leak-Free ML Pipeline

A small machine-learning engineering task demonstrating a **leak-free preprocessing and model pipeline** for binary classification.

## What is included

- `leak_free_pipeline.ipynb` - complete notebook
- `customer_churn.csv` - small synthetic dataset used by the notebook
- `requirements.txt` - Python dependencies

## Requirements covered

### 1. Scaling and encoding inside the pipeline
The notebook uses a `ColumnTransformer` inside a scikit-learn `Pipeline`.

- Numeric features: median imputation + `StandardScaler`
- Categorical features: most-frequent imputation + `OneHotEncoder`
- Logistic Regression is the final estimator

### 2. K-fold cross-validation
The training data is evaluated with **5-fold `StratifiedKFold`** cross-validation.

The complete pipeline is passed to `cross_validate`, so every fold fits its preprocessing only on that fold's training portion.

### 3. No test-to-train leakage
The data is split into training and test sets before cross-validation.

The test set is never used to fit preprocessing, tune the model, or calculate CV scores. It is used only for the final evaluation after the pipeline has been fit on the full training set.

## How to run

### Option 1: Jupyter Notebook

```bash
git clone <YOUR_PUBLIC_REPOSITORY_URL>
cd leak-free-ml-pipeline

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter notebook
```

Open `leak_free_pipeline.ipynb` and run all cells.

## Expected output

The notebook reports:

- Accuracy for each of the 5 CV folds
- Mean CV accuracy
- Mean CV ROC-AUC
- Final held-out test accuracy
- Final classification report

Exact scores can vary if the dataset or random seed is changed. The included notebook uses `random_state=42` for reproducibility.

## Design decision

I used a small local synthetic dataset with both numerical and categorical features. This keeps the submission self-contained and makes it possible to demonstrate both scaling and categorical encoding without relying on an external download.

## Why this is leak-free

The important rule is:

> Anything that learns from feature values must be fitted inside the cross-validation training fold.

Putting imputation, scaling, and encoding inside the scikit-learn pipeline enforces this rule automatically during CV.

## Submission

Push the repository to GitHub and submit the public repository URL.
