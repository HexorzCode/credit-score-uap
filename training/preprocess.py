"""Shared preprocessing and feature engineering pipeline.

Used identically during model training and single-row inference in FastAPI
to prevent training-serving skew.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

CLASS_NAMES: list[str] = ["Poor", "Standard", "Good"]
LABEL_TO_IDX: dict[str, int] = {"Poor": 0, "Standard": 1, "Good": 2}
IDX_TO_LABEL: dict[int, str] = {0: "Poor", 1: "Standard", 2: "Good"}

NUMERIC_RAW_FEATURES: list[str] = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Months",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

ORDINAL_FEATURES: list[str] = ["Credit_Mix"]
ORDINAL_CATEGORIES: list[list[str]] = [["Bad", "Standard", "Good"]]

NOMINAL_FEATURES: list[str] = [
    "Occupation",
    "Payment_of_Min_Amount",
    "Payment_Behaviour",
]

CATEGORICAL_RAW_FEATURES: list[str] = ORDINAL_FEATURES + NOMINAL_FEATURES

RAW_FEATURES: list[str] = NUMERIC_RAW_FEATURES + CATEGORICAL_RAW_FEATURES

ENGINEERED_FEATURES: list[str] = [
    "Debt_to_Income_Ratio",
    "EMI_to_Salary_Ratio",
    "Investment_to_Salary_Ratio",
    "Balance_to_Salary_Ratio",
    "Credit_Burden_Score",
    "Delay_Severity",
]

ALL_NUMERIC_FEATURES: list[str] = NUMERIC_RAW_FEATURES + ENGINEERED_FEATURES
MODEL_INPUT_FEATURES: list[str] = ALL_NUMERIC_FEATURES + CATEGORICAL_RAW_FEATURES

STRING_NUMERIC_COLS: list[str] = [
    "Age",
    "Annual_Income",
    "Num_of_Loan",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Outstanding_Debt",
    "Amount_invested_monthly",
    "Monthly_Balance",
]

VALID_RANGES: dict[str, tuple[float, float]] = {
    "Age": (14.0, 100.0),
    "Annual_Income": (1000.0, 500000.0),
    "Monthly_Inhand_Salary": (100.0, 50000.0),
    "Num_Bank_Accounts": (0.0, 15.0),
    "Num_Credit_Card": (0.0, 15.0),
    "Interest_Rate": (1.0, 40.0),
    "Num_of_Loan": (0.0, 15.0),
    "Num_of_Delayed_Payment": (0.0, 35.0),
    "Changed_Credit_Limit": (-10.0, 40.0),
    "Num_Credit_Inquiries": (0.0, 25.0),
    "Outstanding_Debt": (0.0, 10000.0),
    "Credit_Utilization_Ratio": (0.0, 100.0),
    "Total_EMI_per_month": (0.0, 5000.0),
    "Amount_invested_monthly": (0.0, 5000.0),
    "Monthly_Balance": (-10000.0, 100000.0),
}

_HISTORY_PATTERN = re.compile(r"(\d+)\s*Years?\s*and\s*(\d+)\s*Months?", re.IGNORECASE)


def parse_credit_history_months(series: pd.Series) -> pd.Series:
    """Parse '22 Years and 1 Months' into total months as float."""
    extracted = series.astype(str).str.extract(_HISTORY_PATTERN)
    years = pd.to_numeric(extracted[0], errors="coerce")
    months = pd.to_numeric(extracted[1], errors="coerce")
    return (years * 12.0 + months).astype(float)


def _strip_underscores_to_numeric(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.strip("_").str.strip()
    s = s.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "null": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _fast_group_mode(df: pd.DataFrame, group_col: str, target_col: str) -> pd.Series:
    """Compute per-group mode quickly and return a Series aligned with df.index."""
    valid = df[[group_col, target_col]].dropna()
    if valid.empty:
        return pd.Series(np.nan, index=df.index, dtype=object)
    counts = valid.groupby([group_col, target_col], sort=False).size().reset_index(name="_n")
    counts = counts.sort_values([group_col, "_n"], ascending=[True, False])
    modes = counts.drop_duplicates(subset=[group_col], keep="first").set_index(group_col)[target_col]
    return df[group_col].map(modes)


def clean_raw_dataframe(df: pd.DataFrame, use_customer_denoise: bool = True) -> pd.DataFrame:
    """Clean Kaggle Credit Score Classification noise and invalid sentinels.

    When use_customer_denoise=True and Customer_ID is present, missing/corrupt
    entries are imputed strictly within the same Customer_ID (median for numeric,
    mode for categorical), never crossing between different customers.
    """
    out = df.copy()

    # Replace explicit corrupt sentinels before numeric conversion
    if "Amount_invested_monthly" in out.columns:
        out["Amount_invested_monthly"] = out["Amount_invested_monthly"].replace("__10000__", np.nan)
    if "Monthly_Balance" in out.columns:
        out["Monthly_Balance"] = out["Monthly_Balance"].replace(
            "__-333333333333333333333333333__", np.nan
        )

    # Strip underscores and parse string-encoded numeric columns
    for col in STRING_NUMERIC_COLS:
        if col in out.columns:
            out[col] = _strip_underscores_to_numeric(out[col])

    # Parse other numeric columns safely
    for col in NUMERIC_RAW_FEATURES:
        if col == "Credit_History_Months":
            continue
        if col in out.columns and not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Parse Credit_History_Age -> Credit_History_Months if needed
    if "Credit_History_Months" not in out.columns:
        if "Credit_History_Age" in out.columns:
            out["Credit_History_Months"] = parse_credit_history_months(out["Credit_History_Age"])
        else:
            out["Credit_History_Months"] = np.nan
    else:
        out["Credit_History_Months"] = pd.to_numeric(out["Credit_History_Months"], errors="coerce")

    # Clean Delay_from_due_date by clipping negatives and extreme outliers
    if "Delay_from_due_date" in out.columns:
        out["Delay_from_due_date"] = out["Delay_from_due_date"].clip(lower=0.0, upper=70.0)

    # Apply valid range filters (values outside range become NaN)
    for col, (low, high) in VALID_RANGES.items():
        if col in out.columns:
            mask = (out[col] < low) | (out[col] > high)
            out.loc[mask, col] = np.nan

    # Clean categorical sentinels
    if "Occupation" in out.columns:
        out["Occupation"] = out["Occupation"].replace(
            {"_______": np.nan, "_": np.nan, "": np.nan}
        )
    if "Credit_Mix" in out.columns:
        out["Credit_Mix"] = out["Credit_Mix"].replace({"_": np.nan, "": np.nan})
        out.loc[~out["Credit_Mix"].isin(["Bad", "Standard", "Good"]), "Credit_Mix"] = np.nan
    if "Payment_of_Min_Amount" in out.columns:
        out["Payment_of_Min_Amount"] = out["Payment_of_Min_Amount"].replace({"": np.nan, "_": np.nan})
    if "Payment_Behaviour" in out.columns:
        out["Payment_Behaviour"] = out["Payment_Behaviour"].replace(
            {"!@9#%8": np.nan, "": np.nan, "_": np.nan}
        )

    # Normalize string whitespace for categoricals
    for col in CATEGORICAL_RAW_FEATURES:
        if col in out.columns:
            valid_mask = out[col].notna()
            out.loc[valid_mask, col] = out.loc[valid_mask, col].astype(str).str.strip()

    # Optional per-customer denoising (strictly within same Customer_ID)
    if use_customer_denoise and "Customer_ID" in out.columns:
        for col in NUMERIC_RAW_FEATURES:
            if col in out.columns and out[col].isna().any():
                med = out.groupby("Customer_ID", sort=False)[col].transform("median")
                out[col] = out[col].fillna(med)
        for col in CATEGORICAL_RAW_FEATURES:
            if col in out.columns and out[col].isna().any():
                mode_series = _fast_group_mode(out, "Customer_ID", col)
                out[col] = out[col].fillna(mode_series)

    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 6 domain-specific financial ratio & risk features."""
    out = df.copy()

    outstanding = pd.to_numeric(out["Outstanding_Debt"], errors="coerce")
    annual_income = pd.to_numeric(out["Annual_Income"], errors="coerce")
    total_emi = pd.to_numeric(out["Total_EMI_per_month"], errors="coerce")
    monthly_salary = pd.to_numeric(out["Monthly_Inhand_Salary"], errors="coerce")
    invested = pd.to_numeric(out["Amount_invested_monthly"], errors="coerce")
    balance = pd.to_numeric(out["Monthly_Balance"], errors="coerce")
    interest = pd.to_numeric(out["Interest_Rate"], errors="coerce")
    num_loan = pd.to_numeric(out["Num_of_Loan"], errors="coerce")
    delay_days = pd.to_numeric(out["Delay_from_due_date"], errors="coerce")
    num_delayed = pd.to_numeric(out["Num_of_Delayed_Payment"], errors="coerce")

    out["Debt_to_Income_Ratio"] = outstanding / (annual_income + 1.0)
    out["EMI_to_Salary_Ratio"] = total_emi / (monthly_salary + 1.0)
    out["Investment_to_Salary_Ratio"] = invested / (monthly_salary + 1.0)
    out["Balance_to_Salary_Ratio"] = balance / (monthly_salary + 1.0)
    out["Credit_Burden_Score"] = interest * num_loan
    out["Delay_Severity"] = delay_days * (num_delayed + 1.0)

    for col in ENGINEERED_FEATURES:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)

    return out


def build_preprocessor() -> ColumnTransformer:
    """Build sklearn ColumnTransformer for numeric, ordinal, and nominal features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
            ("nom", nominal_pipeline, NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def extract_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean, readable transformed feature names from fitted ColumnTransformer."""
    raw_names = preprocessor.get_feature_names_out()
    clean_names: list[str] = []
    for name in raw_names:
        for prefix in ("num__", "ord__", "nom__"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        clean_names.append(str(name))
    return clean_names


def base_feature_name(transformed_name: str) -> str:
    """Map one-hot transformed feature names back to their base feature name."""
    for col in NOMINAL_FEATURES:
        if transformed_name.startswith(f"{col}_"):
            return col
    return transformed_name


def prepare_single_input(
    record: dict[str, Any],
    preprocessor: ColumnTransformer,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Prepare a single raw customer dictionary for model inference.

    Returns:
        X_array: np.ndarray of shape (1, n_features) with dtype float32
        df_eng: DataFrame with cleaned + engineered features
    """
    row: dict[str, Any] = {}
    for feat in RAW_FEATURES:
        row[feat] = record.get(feat, np.nan)

    df_raw = pd.DataFrame([row])
    df_clean = clean_raw_dataframe(df_raw, use_customer_denoise=False)
    df_eng = add_engineered_features(df_clean)
    X_trans = preprocessor.transform(df_eng[MODEL_INPUT_FEATURES])
    return np.asarray(X_trans, dtype=np.float32), df_eng
