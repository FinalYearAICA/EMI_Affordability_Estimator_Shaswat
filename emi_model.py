import argparse
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
FEATURES = [
    "Income", "Age", "Dependents", "Occupation", "City_Tier", "Rent",
    "Insurance", "Groceries", "Transport", "Utilities", "Healthcare", "Education",
]


def train_repayment_model():
    df = pd.read_csv(BASE_DIR / "data.csv")
    existing_borrowers = df[df["Loan_Repayment"] > 0].copy()
    X = existing_borrowers[FEATURES]
    y = existing_borrowers["Loan_Repayment"]

    categorical_features = ["Occupation", "City_Tier"]
    numeric_features = [column for column in FEATURES if column not in categorical_features]
    model = make_pipeline(
        ColumnTransformer(
            [
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                ("numeric", StandardScaler(), numeric_features),
            ]
        ),
        Ridge(alpha=10.0),
    )

    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
        },
        n_jobs=-1,
    )

    model.fit(X, y)
    joblib.dump(model, BASE_DIR / "emi_model.pkl")
    return {
        "training_rows": len(X),
        "cv_r2": scores["test_r2"].mean(),
        "cv_mae": -scores["test_mae"].mean(),
        "cv_rmse": -scores["test_rmse"].mean(),
    }


def non_negative_number(value, field_name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a valid number")
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be finite and greater than or equal to zero")
    return number


def calculate_affordable_emi(financial_inputs, safety_reserve_ratio=0.20, total_emi_ratio=0.40):
    if not 0 <= safety_reserve_ratio < 1:
        raise ValueError("safety_reserve_ratio must be between 0 and 1")
    if not 0 <= total_emi_ratio < 1:
        raise ValueError("total_emi_ratio must be between 0 and 1")

    income = non_negative_number(financial_inputs["income"], "income")
    existing_emi = non_negative_number(financial_inputs["existing_emi"], "existing_emi")
    expense_fields = [
        "rent", "insurance", "groceries", "transport", "eating_out",
        "entertainment", "utilities", "healthcare", "education", "miscellaneous",
    ]
    expenses = {
        field: non_negative_number(financial_inputs.get(field, 0), field)
        for field in expense_fields
    }
    total_expenses = sum(expenses.values())
    disposable_income = max(0.0, income - total_expenses - existing_emi)
    safety_reserve = income * safety_reserve_ratio
    maximum_total_emi = income * total_emi_ratio

    remaining_disposable = max(0.0, disposable_income - safety_reserve)
    remaining_ratio_capacity = max(0.0, maximum_total_emi - existing_emi)
    additional_emi = max(0.0, min(remaining_disposable, remaining_ratio_capacity))

    return {
        "monthly_income": income,
        "total_monthly_expenses": total_expenses,
        "existing_emi": existing_emi,
        "monthly_disposable_income": disposable_income,
        "safety_reserve": safety_reserve,
        "additional_affordable_emi": additional_emi,
    }


def calculate_maximum_principal(monthly_emi, annual_interest_rate, tenure_months):
    monthly_emi = non_negative_number(monthly_emi, "monthly_emi")
    annual_interest_rate = non_negative_number(annual_interest_rate, "annual_interest_rate")
    tenure_months = int(tenure_months)
    if tenure_months <= 0:
        raise ValueError("tenure_months must be a positive integer")
    if monthly_emi == 0:
        return 0.0

    monthly_rate = annual_interest_rate / 100 / 12
    if monthly_rate == 0:
        return monthly_emi * tenure_months

    growth = (1 + monthly_rate) ** tenure_months
    return monthly_emi * (growth - 1) / (monthly_rate * growth)


def build_parser():
    parser = argparse.ArgumentParser(description="Rule-based EMI affordability estimator")
    parser.add_argument("--income", type=float, required=True)
    parser.add_argument("--existing-emi", type=float, default=0.0)
    parser.add_argument("--rent", type=float, default=0.0)
    parser.add_argument("--insurance", type=float, default=0.0)
    parser.add_argument("--groceries", type=float, default=0.0)
    parser.add_argument("--transport", type=float, default=0.0)
    parser.add_argument("--eating-out", type=float, default=0.0)
    parser.add_argument("--entertainment", type=float, default=0.0)
    parser.add_argument("--utilities", type=float, default=0.0)
    parser.add_argument("--healthcare", type=float, default=0.0)
    parser.add_argument("--education", type=float, default=0.0)
    parser.add_argument("--miscellaneous", type=float, default=0.0)
    parser.add_argument("--safety-reserve-ratio", type=float, default=0.20)
    parser.add_argument("--total-emi-ratio", type=float, default=0.40)
    parser.add_argument("--annual-interest-rate", type=float, default=10.5)
    parser.add_argument("--tenure-months", type=int, default=60)
    parser.add_argument("--train-model", action="store_true", help="Retrain the Loan_Repayment model with current data")
    return parser


def main():
    args = build_parser().parse_args()
    inputs = {
        "income": args.income,
        "existing_emi": args.existing_emi,
        "rent": args.rent,
        "insurance": args.insurance,
        "groceries": args.groceries,
        "transport": args.transport,
        "eating_out": args.eating_out,
        "entertainment": args.entertainment,
        "utilities": args.utilities,
        "healthcare": args.healthcare,
        "education": args.education,
        "miscellaneous": args.miscellaneous,
    }

    result = calculate_affordable_emi(
        inputs,
        safety_reserve_ratio=args.safety_reserve_ratio,
        total_emi_ratio=args.total_emi_ratio,
    )
    principal = calculate_maximum_principal(
        result["additional_affordable_emi"],
        args.annual_interest_rate,
        args.tenure_months,
    )

    print("EMI Affordability Estimate")
    print(f"Monthly income: {result['monthly_income']:,.2f}")
    print(f"Total monthly expenses: {result['total_monthly_expenses']:,.2f}")
    print(f"Existing EMI obligations: {result['existing_emi']:,.2f}")
    print(f"Monthly disposable income: {result['monthly_disposable_income']:,.2f}")
    print(f"Estimated additional affordable EMI: {result['additional_affordable_emi']:,.2f}")
    print(f"Approximate loan principal: {principal:,.2f}")
    print(f"Interest rate: {args.annual_interest_rate:.2f}% annually")
    print(f"Tenure: {args.tenure_months} months")
    print(
        "Calculation: income - expenses - existing EMI gives disposable income. "
        f"The policy reserves {args.safety_reserve_ratio:.0%} of income for safety and limits "
        f"total EMI to {args.total_emi_ratio:.0%} of income."
    )

    if args.train_model:
        scores = train_repayment_model()
        print(f"Separate Loan_Repayment model CV R2: {scores['cv_r2']:.3f}")
        print(f"Separate Loan_Repayment model CV MAE: {scores['cv_mae']:,.2f}")
        print(f"Separate Loan_Repayment model CV RMSE: {scores['cv_rmse']:,.2f}")
        print("This ML score describes existing-loan repayment prediction, not affordability.")


if __name__ == "__main__":
    main()
