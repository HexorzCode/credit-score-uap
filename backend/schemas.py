"""Pydantic request and response schemas for the Credit Score ML API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


CreditMixType = Literal["Bad", "Standard", "Good"]
PaymentMinType = Literal["NM", "No", "Yes"]
PaymentBehaviourType = Literal[
    "High_spent_Large_value_payments",
    "High_spent_Medium_value_payments",
    "High_spent_Small_value_payments",
    "Low_spent_Large_value_payments",
    "Low_spent_Medium_value_payments",
    "Low_spent_Small_value_payments",
]
CreditClass = Literal["Poor", "Standard", "Good"]


class CustomerFeatures(BaseModel):
    """21 raw features matching training/preprocess.py RAW_FEATURES."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Age": 35,
                "Annual_Income": 39755.36,
                "Monthly_Inhand_Salary": 3188.95,
                "Num_Bank_Accounts": 9,
                "Num_Credit_Card": 10,
                "Interest_Rate": 27,
                "Num_of_Loan": 9,
                "Delay_from_due_date": 49,
                "Num_of_Delayed_Payment": 24,
                "Changed_Credit_Limit": 4.05,
                "Num_Credit_Inquiries": 11,
                "Outstanding_Debt": 1721.47,
                "Credit_Utilization_Ratio": 30.6,
                "Credit_History_Months": 110,
                "Total_EMI_per_month": 154.23,
                "Amount_invested_monthly": 150.24,
                "Monthly_Balance": 294.42,
                "Credit_Mix": "Bad",
                "Occupation": "Entrepreneur",
                "Payment_of_Min_Amount": "Yes",
                "Payment_Behaviour": "Low_spent_Medium_value_payments",
            }
        }
    )

    Age: float = Field(..., ge=14, le=100, description="Usia nasabah (tahun)")
    Annual_Income: float = Field(..., ge=1000, le=500000, description="Pendapatan tahunan (USD)")
    Monthly_Inhand_Salary: float = Field(..., ge=100, le=50000, description="Gaji bersih bulanan (USD)")
    Num_Bank_Accounts: float = Field(..., ge=0, le=15, description="Jumlah rekening bank")
    Num_Credit_Card: float = Field(..., ge=0, le=15, description="Jumlah kartu kredit")
    Interest_Rate: float = Field(..., ge=1, le=40, description="Suku bunga kartu kredit (%)")
    Num_of_Loan: float = Field(..., ge=0, le=15, description="Jumlah pinjaman aktif")
    Delay_from_due_date: float = Field(..., ge=0, le=70, description="Rata-rata keterlambatan jatuh tempo (hari)")
    Num_of_Delayed_Payment: float = Field(..., ge=0, le=35, description="Jumlah pembayaran terlambat")
    Changed_Credit_Limit: float = Field(..., ge=-10, le=40, description="Perubahan batas kredit (%)")
    Num_Credit_Inquiries: float = Field(..., ge=0, le=25, description="Jumlah pengecekan kredit")
    Outstanding_Debt: float = Field(..., ge=0, le=10000, description="Total sisa utang (USD)")
    Credit_Utilization_Ratio: float = Field(..., ge=0, le=100, description="Rasio pemakaian kredit (%)")
    Credit_History_Months: float = Field(..., ge=0, le=600, description="Lama riwayat kredit (bulan)")
    Total_EMI_per_month: float = Field(..., ge=0, le=5000, description="Total cicilan EMI per bulan (USD)")
    Amount_invested_monthly: float = Field(..., ge=0, le=5000, description="Investasi bulanan (USD)")
    Monthly_Balance: float = Field(..., ge=-10000, le=100000, description="Saldo akhir bulanan (USD)")

    Credit_Mix: CreditMixType
    Occupation: str = Field(..., min_length=1, max_length=64)
    Payment_of_Min_Amount: PaymentMinType
    Payment_Behaviour: PaymentBehaviourType


class BatchPredictRequest(BaseModel):
    records: list[CustomerFeatures] = Field(..., min_length=1, max_length=50)


class ModelPredictionResult(BaseModel):
    key: Literal["mlp", "tabnet", "xgboost"]
    name: str
    predicted_class: CreditClass
    confidence: float
    probabilities: dict[CreditClass, float]
    latency_ms: float


class ConsensusResult(BaseModel):
    predicted_class: CreditClass
    confidence: float
    probabilities: dict[CreditClass, float]
    agreement_count: int
    agreement_label: str


class ShapFeatureItem(BaseModel):
    feature: str
    shap_value: float
    abs_value: float
    direction: Literal["positive", "negative"]
    raw_value: str | float


class AttentionFeatureItem(BaseModel):
    feature: str
    attention_weight: float
    raw_value: str | float


class XAIExplanation(BaseModel):
    target_class: CreditClass
    shap_top_features: list[ShapFeatureItem]
    tabnet_attention: list[AttentionFeatureItem]


class PredictResponse(BaseModel):
    models: list[ModelPredictionResult]
    consensus: ConsensusResult
    engineered_features: dict[str, float]
    xai: XAIExplanation
    insights: list[str]


class BatchItemResult(BaseModel):
    index: int
    mlp: CreditClass
    tabnet: CreditClass
    xgboost: CreditClass
    consensus: CreditClass
    confidence: float
    agreement_label: str
    probabilities: dict[CreditClass, float]


class BatchSummary(BaseModel):
    total: int
    distribution: dict[CreditClass, int]
    unanimous_count: int


class BatchPredictResponse(BaseModel):
    results: list[BatchItemResult]
    summary: BatchSummary
