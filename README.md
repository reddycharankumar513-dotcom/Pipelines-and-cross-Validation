# Leak-Free ML Pipeline

A machine-learning engineering project demonstrating a **leak-free preprocessing and model pipeline** for customer churn binary classification, packaged for reproducible training, testing, and API/Docker deployment.

## What is included

- `piplines and cross validation.ipynb` - complete, executed Jupyter notebook walkthrough
- `src/pipeline.py` - reusable leak-free scikit-learn `Pipeline` and evaluation module
- `train.py` - CLI script to train, cross-validate, evaluate, and export the model (`artifacts/churn_pipeline.joblib`) and metrics (`artifacts/metrics.json`)
- `app.py` - FastAPI inference service (`/health`, `/metrics`, `/predict`, `/predict/batch`)
- `Dockerfile` & `.dockerignore` - container image setup for cloud/container deployment
- `tests/test_pipeline.py` - automated pytest suite for the pipeline, CLI training, and API
- `customer_churn.csv` - synthetic dataset (600 rows, 9 columns) used by the notebook and training script
- `requirements.txt` & `requirements-dev.txt` - runtime and development/test dependencies

## Requirements covered

### 1. Scaling and encoding inside the pipeline
The pipeline uses a `ColumnTransformer` inside a scikit-learn `Pipeline`:

- Numeric features (`age`, `income`, `tenure_years`, `monthly_spend`, `support_calls`): median imputation + `StandardScaler`
- Categorical features (`gender`, `plan`, `contract`): most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
- `LogisticRegression(max_iter=1000, random_state=42)` as the final estimator

### 2. K-fold cross-validation
The training data (80%, 480 rows) is evaluated with **5-fold `StratifiedKFold`** cross-validation.
The complete pipeline is passed to `cross_validate`, so every fold fits its preprocessing only on that fold's training portion.

### 3. No test-to-train leakage
The data is split into training (480 rows) and held-out test (120 rows) sets before cross-validation.
The test set is never used to fit preprocessing, tune the model, or calculate CV scores. It is used only once for the final evaluation after fitting on the full training set.

## How to run

### Setup virtual environment

```bash
git clone https://github.com/reddycharankumar513-dotcom/Pipelines-and-cross-Validation.git
cd Pipelines-and-cross-Validation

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
pip install -r requirements-dev.txt
```

### Option 1: Train & export artifacts via CLI

```bash
python train.py
```

This runs 5-fold CV, evaluates on the held-out test set, and writes `artifacts/churn_pipeline.joblib` and `artifacts/metrics.json`.

### Option 2: Run the FastAPI inference server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` - liveness/readiness check
- `GET /metrics` - CV and held-out test metrics
- `POST /predict` - single-customer churn prediction
- `POST /predict/batch` - batch churn prediction
- Interactive Swagger docs at `http://localhost:8000/docs`

Example prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 52,
    "income": 50464.0,
    "tenure_years": 8,
    "monthly_spend": 58.04,
    "support_calls": 1,
    "gender": "Male",
    "plan": "Standard",
    "contract": "Month-to-month"
  }'
```

### Option 3: Docker deployment

```bash
docker build -t churn-pipeline-api .
docker run -p 8000:8000 churn-pipeline-api
```

The container listens on `${PORT:-8000}` and trains/bakes the pipeline artifact at build time.

### Option 4: Jupyter Notebook

```bash
jupyter notebook
```

Open `piplines and cross validation.ipynb` and run all cells.

### Run automated tests

```bash
pytest
```

## Observed results (`random_state=42`)

- **Mean 5-fold CV accuracy:** `0.6479`
- **Mean 5-fold CV ROC-AUC:** `0.6658`
- **Final held-out test accuracy:** `0.6333`
- **Final held-out test ROC-AUC:** `0.6840`

## Why this is leak-free

> Anything that learns from feature values must be fitted inside the cross-validation training fold.

Putting imputation, scaling, and encoding inside the scikit-learn pipeline enforces this rule automatically during CV and at inference time.
