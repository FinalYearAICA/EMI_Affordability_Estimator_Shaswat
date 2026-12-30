import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
FEATURES = [
    "Income",
    "Age",
    "Dependents",
    "Occupation",
    "City_Tier",
    "Rent",
    "Insurance",
    "Groceries",
    "Transport",
    "Utilities",
    "Healthcare",
    "Education",
]
CATEGORICAL = ["Occupation", "City_Tier"]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]

df = pd.read_csv("data.csv")
preprocessor = ColumnTransformer(
    [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", StandardScaler(), NUMERIC),
    ]
)
model = make_pipeline(preprocessor, Ridge(alpha=10.0))

X_all = df[FEATURES]
y_all = df["Loan_Repayment"]
X_train_all, X_test_all, y_train_all, y_test_all = train_test_split(
    X_all,
    y_all,
    test_size=0.20,
    random_state=RANDOM_STATE,
)
model.fit(X_train_all, y_train_all)
all_predictions = model.predict(X_test_all)

print("ALL_ROWS")
print("train_rows", len(X_train_all))
print("test_rows", len(X_test_all))
print("r2", r2_score(y_test_all, all_predictions))
print("mae", mean_absolute_error(y_test_all, all_predictions))
print("rmse", np.sqrt(mean_squared_error(y_test_all, all_predictions)))

nonzero = df[df["Loan_Repayment"] > 0].copy()
X_nonzero = nonzero[FEATURES]
y_nonzero = nonzero["Loan_Repayment"]
X_train_nonzero, X_test_nonzero, y_train_nonzero, y_test_nonzero = train_test_split(
    X_nonzero,
    y_nonzero,
    test_size=0.20,
    random_state=RANDOM_STATE,
)
model.fit(X_train_nonzero, y_train_nonzero)
nonzero_predictions = model.predict(X_test_nonzero)

print("NONZERO_ROWS")
print("source_nonzero_rows", len(nonzero))
print("train_rows", len(X_train_nonzero))
print("test_rows", len(X_test_nonzero))
print("r2", r2_score(y_test_nonzero, nonzero_predictions))
print("mae", mean_absolute_error(y_test_nonzero, nonzero_predictions))
print("rmse", np.sqrt(mean_squared_error(y_test_nonzero, nonzero_predictions)))
