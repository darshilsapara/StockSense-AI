# StockSense AI

Educational machine-learning project using historical TCS (NSE) daily data.

## Project tasks

- Regression: predict the next trading session's closing price.
- Classification: predict whether the next trading session's close is higher than the current close.
- Models: Linear Regression, Decision Tree, Random Forest, SVR, Logistic Regression and Random Forest Classifier.
- Evaluation: chronological train/validation/test split.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the interpreter directly:
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

## Run

The supplied raw CSV is in `data/raw/`.

```powershell
python main.py --clean
```

This cleans the raw CSV, creates model features, trains models, evaluates the selected models on the held-out test period and saves the best pipelines. The chronological split leaves a one-row gap at each boundary because targets are the next session's close.

To retrain later using the existing cleaned data:

```powershell
python main.py
```

To clean the raw CSV and retrain from scratch:

```powershell
python main.py --clean
```

If `data/processed/TCS_features.csv` is already cleaned, run:

```powershell
python main.py
```

## Dashboard

After training:

```powershell
streamlit run dashboard/app.py
```

## Important methodology

- Features use information available at the end of day t to predict day t+1.
- The final row has no known next-day target and is excluded from training.
- `Trades` is excluded because the supplied dataset has many missing values.
- The first rolling-window rows are excluded only after indicators are calculated.
- Data is split chronologically: 70% train, 15% validation, 15% test.
- Validation selects the model. The selected model is refitted on train + validation, then evaluated on the untouched test period.
- Classification label: 1 if next close > current close, otherwise 0.
- This is a college/educational project, not investment advice or a live trading system.
