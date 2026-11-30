# Credit Risk Scoring v2 - Advanced Ensemble Pipeline

This project implements an end-to-end machine learning pipeline for credit risk scoring using the UCI "Default of Credit Card Clients" dataset (30,000 credit card clients in Taiwan, April–September 2005). It leverages ensemble models (LightGBM, XGBoost), SMOTE for imbalanced data handling, and Optuna for automated hyperparameter tuning.

## 🚀 Key Features

- **Data Cleaning**: Merging undocumented categories in `EDUCATION` and `MARRIAGE`, and normalizing payment status codes (`PAY_*`).
- **Feature Engineering**: Four derived features: `credit_util_ratio`, `payment_ratio`, `paid_full` and `late_payment_count`.
- **Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique) applied to the training data only, so no synthetic samples leak into validation or test data.
- **Automated Tuning**: Bayesian optimization with Optuna (TPE sampler, 30 trials per model, fixed seed) for LightGBM and XGBoost.
- **Evaluation**: Logistic Regression baseline vs. boosting models using ROC-AUC, F1-Score, Recall, Precision and confusion matrices.
- **Explainable AI (XAI)**: Feature importance (gain) and a SHAP summary plot showing both the magnitude and the direction of each feature's impact.

## 🛠 Technology Stack

- **Data Processing**: `pandas`, `numpy`, `scikit-learn`
- **Imbalance Handling**: `imbalanced-learn` (SMOTE)
- **Modeling**: `lightgbm`, `xgboost`, `scikit-learn` (Logistic Regression)
- **Hyperparameter Tuning**: `optuna`
- **Visualization**: `matplotlib`, `seaborn`
- **Explainable AI**: `shap`
- **Reporting**: `LaTeX` (source files in `reports/`)

## 📂 Project Structure

```text
credit-rick-scoring/
├── data/
│   ├── raw/             # Original dataset (.xls)
│   └── processed/       # Raw CSV and cleaned + engineered CSV
├── models/              # Optional model checkpoints (.pkl); main.py does not read or write this folder
├── outputs/             # Generated results (git-ignored, recreated by the scripts)
│   ├── compares/        # Metrics, run summary and plots from main.py
│   └── eda/             # Plots from eda.py
├── reports/             # Technical report (LaTeX)
│   ├── chapters/        # One .tex file per chapter
│   ├── images/          # EDA figures used in the report
│   ├── GUIDELINE.md     # How to set up LaTeX and compile the report
│   └── main.tex         # Report entry point
├── src/
│   ├── data_processing/ # Loading, cleaning + feature engineering, splitting and SMOTE
│   ├── models/          # Baseline pipeline and boosting training / tuning logic
│   ├── evaluation/      # Metrics, plots and SHAP
│   ├── utils/           # Shared utility functions
│   ├── eda.py           # Exploratory Data Analysis script
│   └── main.py          # Main pipeline entry point
├── requirements.txt     # Project dependencies
└── README.md            # Project overview
```

## ⚙️ Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/vietcuong13/credit-rick-scoring.git
   cd credit-rick-scoring
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

The results below were produced with Python 3.14.4, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, lightgbm 4.7.0, optuna 5.1.0 and shap 0.54.1.

## 📈 Execution Workflow

Run every command from the project root.

### Step 1: Data Preparation (optional: the processed CSV files are already included)
```bash
python src/data_processing/load_data.py      # -> data/processed/credit_risk_raw.csv
python src/data_processing/data_cleaning.py  # -> data/processed/credit_risk_cleaned.csv
```

### Step 2: Exploratory Data Analysis (optional)
All analysis calls in `main()` of `src/eda.py` are commented out by default, because generating every plot takes a while. Uncomment the ones you need, then run:
```bash
python src/eda.py
```
*Plots are saved to `outputs/eda/` and also shown in a window. The EDA figures used in the report are stored in `reports/images/`.*

### Step 3: Run the Full Pipeline (Baseline + Default + Tuned models)
```bash
python src/main.py
```
*Splits the data (stratified 64/16/20 train/validation/test), applies SMOTE to the training data, trains 5 models (Logistic Regression baseline, LightGBM and XGBoost with default settings, LightGBM and XGBoost tuned with 30 Optuna trials each), evaluates them on the test set and computes SHAP values. It takes about one minute.*

Output files in `outputs/compares/`:

| File | Content |
|---|---|
| `final_model_comparison.csv` | ROC-AUC, F1, Recall and Precision of the 5 models |
| `run_summary.json` | Data sizes, best Optuna parameters, best validation ROC-AUC, confusion matrices |
| `final_roc_comparison.png` | ROC curves of the 5 models |
| `confusion_xgb_tuned.png`, `confusion_lgb_tuned.png` | Confusion matrices of the tuned models |
| `feature_importance_best.png` | Top 10 features (gain) of XGBoost (Tuned) |
| `shap_summary_xgb_best.png` | SHAP summary plot of XGBoost (Tuned) |

All random seeds are fixed (data split, SMOTE, models and the Optuna sampler), so with the package versions listed above a rerun reproduces these results exactly.

### Step 4: Compile the Report
```bash
cd reports
latexmk -xelatex main.tex
```
*The Chapter 4 figures are read from `outputs/compares/`, which is git-ignored. Run Step 3 before compiling. See [`reports/GUIDELINE.md`](reports/GUIDELINE.md) for setting up LaTeX.*

## 📊 Results Summary

Evaluation on the test set: 6,000 clients, 1,327 of them defaulted, classification threshold 0.5.

| Model | ROC-AUC | F1 | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression (Baseline) | 0.7477 | 0.4617 | 0.3542 | **0.6629** |
| LightGBM (Default) | 0.7535 | 0.4919 | 0.5026 | 0.4816 |
| XGBoost (Default) | 0.7506 | 0.4958 | 0.5087 | 0.4835 |
| **XGBoost (Tuned)** | **0.7555** | **0.5038** | **0.5735** | 0.4492 |
| LightGBM (Tuned) | 0.7547 | 0.5028 | 0.5667 | 0.4519 |

- **Ranking ability is similar across models:** ROC-AUC ranges from 0.748 to 0.756, and the two tuned models are practically equivalent.
- **SMOTE shifts the models towards Recall:** the boosting models trained on SMOTE data catch far more defaults (Recall 0.50–0.57 vs. 0.35 for the baseline) at the cost of lower Precision.
- **Payment behaviour drives the predictions:** the derived feature `late_payment_count` has the highest importance (27.5% of the gain) and ranks first in the SHAP analysis.

The full analysis is in the report (`reports/main.tex`, Chapter 4).
