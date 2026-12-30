# EMI Affordability Estimator — Current Architecture

**Document status:** Current implementation

**Project purpose:** Estimate a user's additional monthly loan EMI capacity and approximate maximum loan principal using transparent financial rules, while keeping an exploratory machine-learning component for predicting existing `Loan_Repayment` as a separate task.

**Important design distinction:**

- **Rule-based affordability calculation** determines additional EMI capacity.
- **Machine-learning prediction** estimates existing loan repayment only.
- The ML output is **not** used to approve or label affordability.
- The system does not provide credit approval or financial guarantees.

---

## 1. System Overview

```mermaid
flowchart LR
    A[CSV dataset<br/>data.csv] --> B[Notebook data inspection]
    B --> C[Feature selection]
    C --> D[Train/validation/test split]
    D --> E[Cross-validation model comparison]
    E --> F[Selected existing-borrower Ridge pipeline]
    F --> G[Joblib artifact<br/>emi_model.pkl]

    H[Financial inputs] --> I[Input validation]
    I --> J[Expense aggregation]
    J --> K[Disposable-income calculation]
    K --> L[Safety-policy calculation]
    L --> M[Additional affordable EMI]
    M --> N[Principal calculation]

    G -. Separate predictive component .-> H

    N --> O[Monthly income<br/>Monthly expenses<br/>Existing EMI<br/>Disposable income<br/>Additional EMI<br/>Principal<br/>Rate and tenure]
```

The repository currently has two primary executable paths:

1. **Exploration and experimentation:** `emi_estimator.ipynb`
2. **Interactive affordability calculation:** `emi_model.py`

`emi_model.py` can also retrain a separate linear loan-repayment model on request with `--train-model`.

---

## 2. Repository Structure

| File | Responsibility |
|---|---|
| `emi_estimator.ipynb` | End-to-end notebook: dataset inspection, visualizations, model selection, diagnostics, affordability functions, and principal calculation |
| `emi_model.py` | Command-line affordability application and optional repayment-model training entry point |
| `data.csv` | 20,000-row, 27-column financial dataset used for inspection and ML training |
| `emi_model.pkl` | Serialized scikit-learn model pipeline produced by the notebook or standalone script |
| `ARCHITECTURE.md` | This architecture description |

---

## 3. Technology Stack

### Core libraries

- **Python**
- **pandas** — CSV loading and tabular analysis
- **NumPy** — numeric validation and calculations
- **scikit-learn** — preprocessing, pipelines, cross-validation, estimators, and metrics
- **Joblib** — model serialization
- **Matplotlib** — charts and diagnostic plots

### Machine-learning components

- `ColumnTransformer`
- `OneHotEncoder`
- `StandardScaler`
- `make_pipeline`
- `KFold`
- `cross_validate`
- `permutation_importance`

---

## 4. Dataset Architecture

### Dataset facts

- Rows: **20,000**
- Columns: **27**
- Missing values: **0**
- `Loan_Repayment == 0`: **12,031 rows** (60.2%)
- Negative `Loan_Repayment`: **0**

### Column groups

#### Core financial inputs

| Column | Meaning |
|---|---|
| `Income` | Monthly income |
| `Age` | User age |
| `Dependents` | Number of dependents |
| `Rent` | Monthly rent |
| `Loan_Repayment` | Existing monthly loan repayment; current ML target |
| `Insurance` | Monthly insurance expense |
| `Groceries` | Monthly grocery expense |
| `Transport` | Monthly transportation expense |
| `Eating_Out` | Monthly dining/restaurant expense |
| `Entertainment` | Monthly entertainment expense |
| `Utilities` | Monthly utility expense |
| `Healthcare` | Monthly healthcare expense |
| `Education` | Monthly education expense |
| `Miscellaneous` | Monthly miscellaneous expense |

#### Categorical attributes

| Column | Values/role |
|---|---|
| `Occupation` | Categorical occupation type |
| `City_Tier` | Categorical city tier |

#### Savings and derived fields

| Column | Role |
|---|---|
| `Desired_Savings_Percentage` | Desired savings percentage |
| `Desired_Savings` | Desired savings amount |
| `Disposable_Income` | Dataset-provided disposable income field |
| `Potential_Savings_Groceries` | Dataset-generated grocery savings opportunity |
| `Potential_Savings_Transport` | Dataset-generated transport savings opportunity |
| `Potential_Savings_Eating_Out` | Dataset-generated dining savings opportunity |
| `Potential_Savings_Entertainment` | Dataset-generated entertainment savings opportunity |
| `Potential_Savings_Utilities` | Dataset-generated utility savings opportunity |
| `Potential_Savings_Healthcare` | Dataset-generated healthcare savings opportunity |
| `Potential_Savings_Education` | Dataset-generated education savings opportunity |
| `Potential_Savings_Miscellaneous` | Dataset-generated miscellaneous savings opportunity |

The ML feature set deliberately excludes:

- `Loan_Repayment` from the predictors;
- savings fields;
- `Disposable_Income`; and
- potential-savings fields.

This reduces direct construction leakage and keeps the repayment model focused on the original demographic and expense inputs.

### Provenance assessment

The source does not include provenance documentation or a formula defining how `Loan_Repayment` was generated. The structured categories and continuous values are consistent with a synthetic or generated teaching dataset, but this cannot be confirmed.

The project does not contain:

- an affordability label;
- credit approval outcomes;
- default or delinquency outcomes;
- verified real-world household budgets; or
- a documented target-generation process.

Therefore, no output is described as a real affordability prediction.

---

## 5. Machine-Learning Architecture

### 5.1 Target

```text
y = Loan_Repayment
```

The target represents an existing monthly loan repayment in the dataset. It is **not** a label for affordability, creditworthiness, or suitable EMI.

### 5.2 ML feature set

```text
Income
Age
Dependents
Occupation
City_Tier
Rent
Insurance
Groceries
Transport
Utilities
Healthcare
Education
```

### 5.3 Preprocessing

#### Categorical features

- `Occupation`
- `City_Tier`

Processing:

```python
OneHotEncoder(handle_unknown="ignore")
```

#### Numeric features

All remaining features are numeric.

Processing depends on the candidate:

- Linear and ridge models: `StandardScaler`
- Tree and ensemble models: passthrough numeric values

The notebook assembles preprocessing and estimation using `ColumnTransformer` inside `make_pipeline`. This ensures preprocessing is fitted only with the training/validation data and is bundled with the estimator.

### 5.4 Model candidates and evaluation architecture

The notebook evaluates a two-part problem rather than applying one model to zero and non-zero targets:

**Loan-status classifier candidates**, cross-validated on the 80% partition:

- Dummy classifier using the most-frequent class
- Logistic Regression
- Random Forest
- Gradient Boosting

**Repayment-amount regressor candidates**, trained only on `Loan_Repayment > 0` rows:

- Dummy regressor using the mean
- Ridge Regression with `alpha=10.0`
- Random Forest with 100 estimators and minimum leaf size 5
- Gradient Boosting

All preprocessing remains inside scikit-learn pipelines. Categorical features use `OneHotEncoder(handle_unknown="ignore")`; ridge models also scale numeric features with `StandardScaler`. Forbidden derived columns are excluded.

### 5.5 Stratified 80/20 data split

The current diagnostic uses one reproducible split stratified on `Loan_Repayment > 0`:

- 80% train/validation: 16,000 rows
- 20% test: 4,000 rows
- Random seed: 42
- Train positive/zero: 6,375 / 9,625
- Test positive/zero: 1,594 / 2,406
- Positive share train/test: 39.8438% / 39.8500%

Model selection is performed only on the 16,000-row partition. The test partition is not used for candidate or feature selection.

```mermaid
flowchart TD
    A[20,000 records] --> B[Stratified 80/20 split]
    B --> C[16,000 train/validation]
    B --> D[4,000 held-out test]
    C --> E[3-fold classifier CV on loan status]
    C --> F[3-fold amount CV on non-zero borrowers]
    E --> G[Classifier probabilities]
    F --> H[Amount predictions]
    G --> I[Combined probability-times-amount evaluation]
    H --> I
    D --> J[One final test comparison]
```

### 5.6 Evaluation metrics

Classifier metrics:

| Metric | Meaning |
|---|---|
| ROC AUC | Ranking ability across loan-status probabilities |
| PR AUC | Precision-recall ranking quality, especially relevant to the positive class |
| Brier score | Calibration and probability accuracy; lower is better |

Regressor and combined-model metrics:

| Metric | Meaning |
|---|---|
| R² | Fraction of target variance explained |
| MAE | Average absolute repayment-prediction error |
| RMSE | Prediction error with stronger penalty for large errors |

### 5.7 Reproduction and diagnostic results

With identical 12 base features, a Ridge pipeline with `alpha=10.0`, and seed 42:

| Population | Test rows | R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| All rows | 4,000 | 0.157269 | ₹2,469.02 | ₹3,851.10 |
| Non-zero rows only | 1,594 | 0.777759 | ₹1,623.81 | ₹2,755.31 |

The earlier reported non-zero R² of approximately 0.79 is consistent with this reproduction: the present reproduction produces 0.777759. The difference is small and could have resulted from a different split, different Ridge/feature configuration, or simply rounding and older environment behavior.

The main discrepancy is explained by target population and R² variance:

- All-row R² is affected by 12,031 zero targets and the model's inability to distinguish them in a single continuous estimator.
- The non-zero population excludes 60.2% of users and has a smaller, different target distribution.
- The 0.777759 non-zero score must not be interpreted as all-user affordability accuracy.

### 5.8 Classifier, regressor and combined-model findings

Three-fold stratified cross-validation on the 16,000-row partition found:

| Loan-status classifier | ROC AUC | PR AUC | Brier score |
|---|---:|---:|---:|
| Logistic Regression | 0.493328 | 0.393306 | 0.240137 |
| Gradient Boosting | 0.502511 | 0.400894 | 0.241488 |
| Random Forest | 0.493505 | 0.395401 | 0.245527 |
| Dummy (most frequent) | 0.500000 | 0.398438 | 0.398438 |

Classifier ROC AUC values are near 0.5, so loan-status classification has essentially no predictive signal. The project should frame its ML component as a repayment-amount model for existing borrowers, not as an affordability or loan-existence classifier.

Cross-validation for non-zero repayment amount on 6,375 training rows found:

| Amount regressor | CV R² mean | CV MAE mean | CV RMSE mean |
|---|---:|---:|---:|
| Ridge | 0.785523 | ₹1,572.45 | ₹2,547.91 |
| Random Forest | 0.753092 | ₹1,605.59 | ₹2,751.39 |
| Gradient Boosting | 0.735325 | ₹1,607.86 | ₹2,854.70 |
| Dummy mean | -0.000758 | ₹3,490.89 | ₹5,547.07 |

Ridge was therefore selected as the repayment-amount model.

The combined model used logistic regression for `P(Loan_Repayment > 0)` and non-zero-only Ridge for predicted amount. It was compared with an all-row Ridge model using the same folds and same 4,000 test rows:

| Model | 3-fold CV R² | 3-fold CV MAE | 3-fold CV RMSE | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic × Ridge amount | 0.188649 | ₹2,487.36 | ₹3,885.78 | 0.174358 | ₹2,491.72 | ₹3,750.42 |
| All-row Ridge | 0.188646 | ₹2,488.08 | ₹3,884.57 | 0.157026 | ₹2,491.74 | ₹3,789.58 |

The combined model slightly improved test R² and RMSE, but had nearly identical cross-validation RMSE. The improvement is not strong enough to overcome the near-random loan-status classifier. The final chosen framing is an existing-borrower amount model: Ridge trained only on non-zero rows.

### 5.9 Feature-addition CV test

Cross-validation tested the 12 base features against the 15-feature set containing `Eating_Out`, `Entertainment`, and `Miscellaneous`. No forbidden or derived fields were used.

| Population | Feature set | CV R² mean | CV MAE mean | CV RMSE mean |
|---|---|---:|---:|---:|
| All 80% users | Base 12 | 0.185614 | ₹2,493.24 | ₹3,893.74 |
| All 80% users | Extended 15 | 0.185891 | ₹2,493.55 | ₹3,892.88 |
| Non-zero 80% users | Base 12 | 0.785523 | ₹1,572.45 | ₹2,547.91 |
| Non-zero 80% users | Extended 15 | 0.784002 | ₹1,579.22 | ₹2,556.41 |

The three added features provided a negligible all-user RMSE improvement of approximately ₹0.86 but worsened the non-zero-borrower RMSE by approximately ₹8.50. The 12 base features are retained as the chosen feature set.

### 5.10 Diagnostics

The notebook calculates:

- actual-versus-predicted scatter plots;
- residual-versus-predicted plots;
- CV model-performance comparison;
- income-versus-expense plots;
- income-versus-dataset-disposable-income plots;
- permutation feature importance.

Permutation importance randomly shuffles each feature and measures the resulting change in RMSE. It measures practical predictive importance for the selected pipeline on held-out or test data.

### 5.11 Final chosen serialization

The final ML artifact is:

```text
emi_model.pkl
```

It contains a complete scikit-learn pipeline with:

- `OneHotEncoder(handle_unknown="ignore")` for occupation and city tier;
- `StandardScaler` for numeric features;
- Ridge Regression with `alpha=10.0`;
- the 12 base feature names; and
- training only on `Loan_Repayment > 0` records.

The standalone script trains and saves the same pipeline. It uses three-fold shuffled cross-validation on every non-zero record and then fits the final pipeline on all non-zero records. The rule-based affordability engine remains separate and unchanged.

### 5.12 Serialization compatibility note

The standalone script no longer trains an all-row Linear Regression model. It now matches the notebook's chosen existing-borrower Ridge pipeline.
---

## 6. Rule-Based Affordability Architecture

The affordability engine is implemented in `emi_estimator.ipynb` and `emi_model.py`. It is deterministic and does not depend on the ML model.

### 6.1 Inputs

| Input | Required? | Default | Constraint |
|---|---:|---:|---|
| Monthly income | Yes | None | Finite and non-negative |
| Existing EMI | No | 0 | Finite and non-negative |
| Rent | No | 0 | Finite and non-negative |
| Insurance | No | 0 | Finite and non-negative |
| Groceries | No | 0 | Finite and non-negative |
| Transport | No | 0 | Finite and non-negative |
| Eating out | No | 0 | Finite and non-negative |
| Entertainment | No | 0 | Finite and non-negative |
| Utilities | No | 0 | Finite and non-negative |
| Healthcare | No | 0 | Finite and non-negative |
| Education | No | 0 | Finite and non-negative |
| Miscellaneous | No | 0 | Finite and non-negative |
| Safety reserve ratio | No | 20% | Between 0 and 1 |
| Total EMI ratio | No | 40% | Between 0 and 1 |
| Annual interest rate | No | 10.5% | Finite and non-negative |
| Tenure | No | 60 months | Positive integer |

### 6.2 Expense aggregation

```text
Total Monthly Expenses =
    Rent
  + Insurance
  + Groceries
  + Transport
  + Eating Out
  + Entertainment
  + Utilities
  + Healthcare
  + Education
  + Miscellaneous
```

### 6.3 Disposable income

```text
Monthly Disposable Income =
    max(0, Monthly Income - Total Monthly Expenses - Existing EMI)
```

This prevents the calculation from reporting negative disposable income.

### 6.4 Safety reserve

Default reserve:

```text
Safety Reserve = Monthly Income × 20%
```

This is a configurable policy assumption. It is not a legal, lending, or universal financial standard.

### 6.5 EMI ratio limit

Default maximum total EMI burden:

```text
Maximum Total EMI = Monthly Income × 40%
```

A 40% limit means existing and additional EMI must remain within this policy boundary.

### 6.6 Additional EMI capacity

Two independent limits are calculated:

```text
Remaining Disposable Capacity
= max(0, Monthly Disposable Income - Safety Reserve)

Remaining EMI-Ratio Capacity
= max(0, Maximum Total EMI - Existing EMI)

Additional Affordable EMI
= max(0, min(Remaining Disposable Capacity,
              Remaining EMI-Ratio Capacity))
```

This implementation ensures:

- additional EMI cannot be negative;
- existing EMI is subtracted only once;
- disposable income is not consumed below zero;
- expenses and required policy ratios are not represented as negative values;
- additional EMI never exceeds remaining disposable income;
- additional EMI never exceeds remaining EMI-ratio capacity.

### 6.7 Input validation behavior

Each numeric input is:

1. converted to `float`;
2. checked for conversion errors;
3. checked for finite values using `isfinite`;
4. rejected if negative.

Invalid ratios and tenure values raise `ValueError`.

### 6.8 ML isolation

The rule-based engine does not call `selected_model`, `emi_model.pkl`, or the ML repayment prediction. This separation is intentional:

- ML estimates a historical or dataset-defined repayment amount.
- Financial rules calculate how much capacity is available under explicit assumptions.

---

## 7. Loan-Principal Architecture

### 7.1 Standard EMI formula

```text
EMI = P × r × (1+r)^n / ((1+r)^n - 1)

P = principal
r = annual interest rate / 100 / 12
n = tenure in months
```

### 7.2 Inverse principal formula

```text
P = EMI × ((1+r)^n - 1) / (r × (1+r)^n)
```

### 7.3 Zero-interest formula

When the monthly rate is zero:

```text
P = EMI × tenure months
```

### 7.4 Special cases

- Monthly EMI = 0 → principal = 0
- Tenure ≤ 0 → `ValueError`
- Negative annual interest rate → `ValueError`
- Negative EMI → `ValueError`
- Monthly rate = 0 → zero-interest formula
- Positive rate → standard amortization inverse formula

### 7.5 Principal interpretation

The principal is an approximate starting estimate. It assumes:

- a fixed interest rate;
- fixed monthly payments;
- no fees or taxes;
- no changing interest rate;
- no payment holidays;
- no prepayment;
- no insurance or processing charges; and
- EMI payments begin normally at the end of each period.

Actual lender quotes may differ.

---

## 8. Notebook Data and Model Flow

```mermaid
flowchart TD
    A[Read data.csv] --> B[Inspect shape, types and missing values]
    B --> C[Check target distribution and zero-loan rows]
    C --> D[Plot target and income relationship]
    D --> E[Select 12 base ML features]
    E --> F[Create stratified 80/20 split]
    F --> G[Compare classifier candidates on 16,000 rows]
    F --> H[Compare amount candidates on non-zero 80% rows]
    G --> I[Near-random loan-status signal]
    H --> J[Select Ridge for existing borrowers]
    J --> K[Cross-validate on all 7,969 non-zero rows]
    K --> L[Fit Ridge on all non-zero rows]
    L --> M[Save emi_model.pkl]
    O[Financial inputs] --> P[Rule-based validation]
    P --> Q[Expense aggregation]
    Q --> R[Disposable-income calculation]
    R --> S[Safety and EMI-ratio limits]
    S --> T[Additional EMI]
    T --> U[Loan-principal formula]
```

---

## 9. CLI Architecture

`emi_model.py` exposes the affordability application through command-line arguments.

### Core command

```powershell
python emi_model.py --income 50000 --existing-emi 5000 --rent 12000 --insurance 1500 --groceries 6000 --transport 3000 --utilities 3000 --healthcare 2000 --education 2500 --annual-interest-rate 10.5 --tenure-months 60
```

### Optional retraining

```powershell
python emi_model.py --income 50000 --train-model
```

`--train-model` triggers a linear repayment-model training path.

### CLI output

The application prints:

1. Monthly income
2. Total monthly expenses
3. Existing EMI obligations
4. Monthly disposable income
5. Estimated additional affordable EMI
6. Approximate loan principal
7. Selected annual interest rate
8. Selected tenure
9. A short explanation of policy assumptions

If training is requested, it additionally prints test R² and MAE for the separate `Loan_Repayment` model and explicitly identifies that score as not affordability accuracy.

---

## 10. Visualization Architecture

The notebook includes:

- target distribution with 99th-percentile capping;
- income versus existing loan repayment;
- income versus listed monthly expenses;
- income versus dataset disposable income;
- cross-validation RMSE comparison;
- actual-versus-predicted repayment;
- residual plot;
- permutation feature-importance plot.

The 99th-percentile target plot is descriptive; it is used for readable visualization, not for changing the underlying target during model training.

---

## 11. Reproducibility

Reproducibility controls include:

- fixed random seed `42`;
- fixed 80/20 split;
- fixed cross-validation seed;
- fixed randomized model settings where available;
- use of pipelines to keep preprocessing tied to fitted estimators.

The standalone script's `train_repayment_model()` also uses `RANDOM_STATE = 42`.

---

## 12. Current Architectural Boundaries

```mermaid
flowchart LR
    subgraph ML Component
        D[data.csv] --> P[Preprocessing Pipeline]
        P --> R[Loan Repayment Estimator]
        R --> S[emi_model.pkl]
    end

    subgraph Rule-Based Component
        U[User Financial Inputs] --> V[Validate and Normalize]
        V --> W[Calculate Disposable Income]
        W --> X[Apply Safety Policy]
        X --> Y[Calculate Additional EMI]
        Y --> Z[Invert EMI Formula]
    end

    S -. not used for affordability decision .-> X
```

This is a layered, but currently non-UI architecture:

- data and experimentation layer;
- ML training and serialization layer;
- rule-based financial calculation layer;
- CLI presentation layer;
- notebook analysis and reporting layer.

There is no database, web API, user interface, authentication, logging system, monitoring system, or persistent user-profile layer in the current implementation.

---

## 13. Limitations and Risks

### Dataset limitations

- No confirmed real-world provenance.
- No documented target-generation formula.
- No affordability label.
- No actual credit/default outcomes.
- Synthetic or generated relationships may not generalize.

### Modeling limitations

- The ML target is not an affordability concept.
- All-row Ridge R² is low at approximately 15.7% and should not be presented as overall model accuracy.
- Non-zero Ridge R² is approximately 77.8% in direct reproduction, but applies only to existing-borrower records.
- Loan-status classifier ROC AUC is near 0.5, so no reliable positive-loan classification is demonstrated.
- Added expense features provide no meaningful CV benefit for existing-borrower prediction.
- Combined probability-times-amount behavior is nearly identical to Ridge CV performance and does not justify a complex all-user model.
- No hyperparameter optimization is guaranteed to improve real-world validity.
- Random forest and gradient-boosting comparisons are only dataset evaluations.

### Financial-calculation limitations

- No taxes or variable living costs are considered unless entered as miscellaneous or specific expense fields.
- Dependents are not incorporated into the standalone/default affordability formula unless a user converts them into explicit expense inputs.
- The dataset `Disposable_Income` field is not used by the rule engine; the project calculates a fresh value from user-entered amounts.
- Savings are not automatically included in total expenses.
- The ratio-based policy may differ from lender standards.
- Principal is not guaranteed or a credit offer.

### System limitations

- No GUI or web application.
- No REST API.
- No production validation service.
- No central configuration file.
- No automated test suite.
- No model registry or versioning metadata.
- No drift monitoring.
- No audit log for calculations.
- No financial-regulatory/compliance controls.

---

## 14. Potential Future Architecture

A production-ready evolution could add:

```mermaid
flowchart LR
    C[Web or mobile client] --> API[REST API]
    API --> VP[Validation and policy service]
    VP --> FE[Affordability engine]
    FE --> PR[Principal calculator]

    API --> MLE[ML prediction service]
    MLE --> MR[Model registry and versioning]
    MR --> MP[Approved repayment model]

    API --> DB[(User profiles and audit log)]
    API --> MON[Metrics and monitoring]
    MON --> DRIFT[Data/model drift detection]

    FE -. independent of .-> MLE
```

Recommended future enhancements:

- create a small FastAPI or web interface;
- centralize configuration in a policy file;
- include dependents through explicit household-cost assumptions;
- add unit tests for every financial formula;
- add notebook execution tests;
- add model version metadata;
- add baseline and post-change metrics;
- add API request/response schemas;
- add audit logs for policy decisions;
- add principal and amortization schedule outputs;
- separate affordability policy configuration from code;
- evaluate the ML model with explicit target-leakage and data-quality tests;
- add confidence intervals or clearly report uncertainty;
- do not present ML repayment estimates as affordability results.

---

## 15. Summary

The current project is a two-part estimator:

1. **An exploratory regression pipeline** predicts existing `Loan_Repayment` from demographic and monthly-expense features.
2. **A deterministic financial-rule engine** calculates disposable income, applies configurable EMI/safety policies, estimates additional affordable EMI, and derives a maximum approximate principal.

The two parts are intentionally separated. The ML component's weak R² result does not determine affordability. Affordability is based on explicit financial inputs and configurable assumptions, while the result is clearly limited to estimation rather than approval or financial advice.
