# Telecom Customer Churn: Data Quality, EDA and Baseline Models

Course assignment (junior data science team). Investigates customer churn in the IBM Telco sample dataset, audits data quality, compares preprocessing choices, and builds two baseline classifiers (Logistic Regression and K-Nearest Neighbors) evaluated on a held-out test set.

## Repository contents
| Path | Description |
|---|---|
| `churn_analysis.ipynb` | Full pipeline: audit, cleaning, split, EDA, hypotheses, modeling, evaluation, recommendation |
| `requirements.txt` | Python dependencies |
| `figures/` | All figures produced by the notebook (workflow, 5+ EDA plots, K selection, confusion matrices, ROC) |
| `results/` | CSV tables with every number quoted in the report |
| `data/` | Created at run time. **The CSV is not committed** (see licence note) |

## How to reproduce
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute churn_analysis.ipynb --output churn_analysis_executed.ipynb
```
Or open `churn_analysis.ipynb` in Jupyter / Google Colab and choose *Run all*. Runtime is about 1 minute. Random seed is 42 throughout.

## Dataset acquisition
IBM Telco Customer Churn sample data (fictional telecom company, 7,043 customers, 21 columns). The notebook downloads it automatically from:
`https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
It is also available on Kaggle ("Telco Customer Churn", blastchar) and Hugging Face (`scikit-learn/churn-prediction`).

**Licence note.** IBM does not publish an explicit licence for this data file; third-party mirrors label it CC BY 4.0. It is used here for non-commercial coursework and is not redistributed in this repository.

## Key design decisions
* Data cleaning that learns nothing from the data (type conversion, relabelling) is done first; **the stratified 80/20 split happens before** any fitted transformation. Imputation, scaling, encoding, K and the decision threshold are fitted on training data only.
* Missing `TotalCharges` (11 blank strings, all `tenure == 0`): three treatments compared (drop, set to 0, median impute).
* Features: `customerID` dropped (identifier); `TotalCharges` dropped (redundant with tenure x monthly charges, sign-unstable); `gender` dropped (no association).
* K for KNN chosen by 5-fold cross-validated ROC-AUC on the training set.
* Decision threshold chosen on out-of-fold training predictions under an **assumed** 5:1 false-negative:false-positive cost ratio.

## Headline results (test set)
Logistic Regression and KNN reach a ROC-AUC of about 0.84; the difference is not statistically distinguishable (bootstrap CI includes 0). Logistic Regression is recommended for interpretability; see section 11 of the notebook for trade-offs, limitations and recommendations.
