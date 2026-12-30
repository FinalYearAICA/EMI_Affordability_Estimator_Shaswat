# EMI Affordability Estimator

A Python project that combines exploratory machine learning with a transparent, rule-based monthly EMI affordability estimator.

The ML component estimates **existing** `Loan_Repayment`; it does not predict loan approval or affordability. The affordability and maximum-principal results are produced only by the rule-based calculations in `emi_model.py` and the notebook.

## Project workflow

```mermaid
flowchart LR
    A[data.csv] --> B[Inspect and visualize dataset]
    B --> C[Select existing-loan features]
    C --> D[Train/validation/test split]
    D --> E[Compare Ridge and other ML models]
    E --> F[Fit existing-borrower Ridge pipeline]
    F --> G[Save emi_model.pkl]

    H[Financial inputs] --> I[Validate non-negative values]
    I --> J[Calculate disposable income]
    J --> K[Apply reserve and EMI policy]
    K --> L[Additional affordable EMI]
    L --> M[Invert monthly EMI formula]
    M --> N[Approximate maximum principal]

    G -. Separate ML component .-> H
```

1. Load 20,000 financial records from `data.csv`.
2. Inspect missing values, loan status, distributions, and relationships.
3. Use `Loan_Repayment` only as an existing-obligation regression target.
4. Compare models using stratified splits and cross-validation.
5. Fit a Ridge pipeline on non-zero `Loan_Repayment` records.
6. Serialize the final pipeline to `emi_model.pkl`.
7. Accept the user's income, expenses, existing EMI, interest rate, and tenure.
8. Validate inputs and calculate disposable income.
9. Apply the safety reserve and total-EMI limits.
10. Convert the resulting affordable EMI into an approximate principal.

## Repository files

| File | Purpose |
|---|---|
| `data.csv` | Financial dataset with 20,000 rows and 27 columns |
| `emi_estimator.ipynb` | End-to-end exploratory analysis, model training, diagnostics, and rule demonstrations |
| `emi_model.py` | Command-line estimator and optional standalone ML retraining script |
| `emi_model.pkl` | Serialized scikit-learn model pipeline |
| `ARCHITECTURE.md` | Detailed implementation architecture |
| `diagnose_scores.py` | Diagnostic script for reproducing selected model scores |

## Setup

Requires Python and the dependencies used by the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

Run from the project directory so relative paths resolve correctly.

## Run the affordability estimator

Minimum example:

```powershell
python emi_model.py --income 50000 --existing-emi 5000
```

Full example:

```powershell
python emi_model.py \
  --income 50000 \
  --existing-emi 5000 \
  --rent 12000 \
  --insurance 1500 \
  --groceries 6000 \
  --transport 3000 \
  --eating-out 2500 \
  --entertainment 2000 \
  --utilities 3000 \
  --healthcare 2000 \
  --education 1000 \
  --miscellaneous 1500 \
  --safety-reserve-ratio 0.20 \
  --total-emi-ratio 0.40 \
  --annual-interest-rate 10.5 \
  --tenure-months 60
```

PowerShell uses a backtick (`` ` ``), not the backslash used in Unix shells, for line continuation. The one-line form above is safest in PowerShell.

### Optional model retraining

```powershell
python emi_model.py --income 50000 --train-model
```

This retrains `emi_model.pkl` using rows where `Loan_Repayment > 0`, prints the standalone cross-validation metrics, and prints the affordability result for the supplied inputs.

## Input fields

### Dataset fields used by the ML model

| Field | Type | Meaning |
|---|---|---|
| `Income` | Numeric | Monthly household income |
| `Age` | Numeric | Applicant age |
| `Dependents` | Numeric | Number of dependents |
| `Occupation` | Categorical | Occupation category |
| `City_Tier` | Categorical | City tier category |
| `Rent` | Numeric | Monthly rent |
| `Insurance` | Numeric | Monthly insurance cost |
| `Groceries` | Numeric | Monthly grocery spending |
| `Transport` | Numeric | Monthly transportation cost |
| `Utilities` | Numeric | Monthly utility cost |
| `Healthcare` | Numeric | Monthly healthcare cost |
| `Education` | Numeric | Monthly education cost |

The ML target is `Loan_Repayment`, a numeric existing monthly loan obligation.

### Command-line affordability fields

| Argument | Default | Rules |
|---|---:|---|
| `--income` | Required | Finite, greater than or equal to zero |
| `--existing-emi` | `0` | Existing monthly loan payments |
| `--rent` | `0` | Monthly rent |
| `--insurance` | `0` | Monthly insurance expense |
| `--groceries` | `0` | Monthly grocery expense |
| `--transport` | `0` | Monthly transport expense |
| `--eating-out` | `0` | Monthly dining expense |
| `--entertainment` | `0` | Monthly entertainment expense |
| `--utilities` | `0` | Monthly utility expense |
| `--healthcare` | `0` | Monthly healthcare expense |
| `--education` | `0` | Monthly education expense |
| `--miscellaneous` | `0` | Monthly miscellaneous expense |
| `--safety-reserve-ratio` | `0.20` | Share of income reserved after expense and EMI deductions; must be from 0 up to but not including 1 |
| `--total-emi-ratio` | `0.40` | Maximum existing-plus-new monthly EMI as a share of income; must be from 0 up to but not including 1 |
| `--annual-interest-rate` | `10.5` | Annual interest rate percentage; must be non-negative |
| `--tenure-months` | `60` | Positive integer loan tenure |
| `--train-model` | Disabled | Retrain the separate `Loan_Repayment` model |

All financial values should use the same currency and are interpreted as monthly amounts. The examples use Indian rupees, but the implementation does not require a specific currency.

## Affordability calculation

The estimator first validates all values and sums the monthly expense fields:

```text
Total expenses = rent + insurance + groceries + transport
               + eating_out + entertainment + utilities
               + healthcare + education + miscellaneous
```

It then calculates disposable income:

```text
Disposable income = max(0, income - total expenses - existing EMI)
```

The default policy applies two limits:

```text
Safety reserve = income × 20%
Maximum total EMI = income × 40%

Disposable capacity = max(0, disposable income - safety reserve)
Ratio capacity = max(0, maximum total EMI - existing EMI)

Additional affordable EMI = max(0, min(Disposable capacity, Ratio capacity))
```

The result is the lower of the amount remaining after expenses and the safety reserve, or the amount remaining under the total-EMI ratio. This is a configurable policy, not a lender or regulatory rule.

## Maximum principal calculation

Given a monthly EMI $E$, monthly interest rate $r$, and tenure $n$ months, the maximum principal $P$ is estimated by inverting the standard amortizing-loan formula:

$$
P = E \times \frac{(1+r)^n-1}{r(1+r)^n}
$$

Here:

- $E$ is `additional_affordable_emi`
- $r$ is `annual_interest_rate / 100 / 12`
- $n$ is `tenure_months`

If $r = 0$, the implementation uses:

$$
P = E \times n
$$

The formula assumes regular payments, a constant interest rate, no fees, and no changes in income or expenses.

## Output fields

### Affordability output

| Output | Meaning |
|---|---|
| `monthly_income` | Validated monthly income |
| `total_monthly_expenses` | Sum of all listed monthly expense fields |
| `existing_emi` | Existing monthly loan repayment obligation |
| `monthly_disposable_income` | Income minus expenses and existing EMI, floored at zero |
| `safety_reserve` | Income multiplied by `safety_reserve_ratio` |
| `additional_affordable_emi` | Maximum monthly EMI remaining under both policy limits |

The CLI also prints:

| Output | Meaning |
|---|---|
| Approximate loan principal | Principal supported by the affordable EMI under the EMI formula |
| Interest rate | Annual percentage rate used in principal calculation |
| Tenure | Loan duration in months |

### Optional ML training output

With `--train-model`, the script prints:

| Output | Meaning |
|---|---|
| Training rows | Number of records with `Loan_Repayment > 0` |
| CV R² | Mean cross-validation variance explained |
| CV MAE | Mean absolute existing-repayment prediction error |
| CV RMSE | Root mean square existing-repayment prediction error |

These metrics measure prediction of existing repayment amounts, not affordability or approval.

## Machine-learning details

- **Target:** `Loan_Repayment`
- **Population:** only records where `Loan_Repayment > 0`
- **Categorical preprocessing:** `OneHotEncoder(handle_unknown="ignore")`
- **Numeric preprocessing:** `StandardScaler` for Ridge
- **Estimator:** Ridge regression with `alpha=10.0`
- **Cross-validation:** 3-fold shuffled `KFold` with random seed 42
- **Serialization:** `joblib.dump()` to `emi_model.pkl`

The notebook also compares Ridge with baseline, linear, random forest, extra-trees, gradient-boosting, and combined status/amount approaches. The selected standalone pipeline is the Ridge amount regressor for existing borrowers.

## Run the notebook

Open `emi_estimator.ipynb` in VS Code or Jupyter, configure a Python kernel, then run the cells from top to bottom.

The notebook provides:

- dataset inspection and provenance assessment;
- train/test splitting and model comparison;
- classifier and amount-regressor diagnostics;
- feature-addition tests;
- residual and feature-importance plots;
- rule-based affordability demonstration;
- maximum-principal demonstration; and
- model artifact verification.

## Limitations

- The dataset has no validated affordability or loan-approval label.
- The data source and target-generation process are undocumented.
- ML estimates existing loan repayment and must not be interpreted as creditworthiness.
- The 20% reserve and 40% EMI limits are illustrative assumptions.
- Principal is approximate and assumes a constant rate and fixed monthly payment.
- Real lending decisions require verified income, debts, credit history, fees, taxes, insurance, and local regulations.
- This project does not provide credit approval or financial advice.
