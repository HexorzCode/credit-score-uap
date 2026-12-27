"""ML inference and XAI service for MLP, TabNet, and XGBoost models."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from pytorch_tabnet.tab_model import TabNetClassifier
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.models.mlp import CreditScoreMLP, load_mlp, predict_proba_mlp
from training.preprocess import (
    CLASS_NAMES,
    ENGINEERED_FEATURES,
    base_feature_name,
    prepare_single_input,
)

FEATURE_LABELS_ID: dict[str, str] = {
    "Age": "Usia",
    "Annual_Income": "Pendapatan Tahunan",
    "Monthly_Inhand_Salary": "Gaji Bersih Bulanan",
    "Num_Bank_Accounts": "Jumlah Rekening Bank",
    "Num_Credit_Card": "Jumlah Kartu Kredit",
    "Interest_Rate": "Suku Bunga (%)",
    "Num_of_Loan": "Jumlah Pinjaman Aktif",
    "Delay_from_due_date": "Hari Keterlambatan",
    "Num_of_Delayed_Payment": "Frekuensi Telat Bayar",
    "Changed_Credit_Limit": "Perubahan Limit Kredit (%)",
    "Num_Credit_Inquiries": "Pengecekan Kredit",
    "Outstanding_Debt": "Sisa Utang",
    "Credit_Utilization_Ratio": "Rasio Pemakaian Kredit (%)",
    "Credit_History_Months": "Lama Riwayat Kredit (bln)",
    "Total_EMI_per_month": "Total Cicilan EMI/bln",
    "Amount_invested_monthly": "Investasi/bln",
    "Monthly_Balance": "Saldo Bulanan",
    "Credit_Mix": "Kualitas Kredit (Credit Mix)",
    "Occupation": "Pekerjaan",
    "Payment_of_Min_Amount": "Bayar Minimum",
    "Payment_Behaviour": "Perilaku Pembayaran",
    "Debt_to_Income_Ratio": "Rasio Utang / Pendapatan",
    "EMI_to_Salary_Ratio": "Rasio Cicilan / Gaji",
    "Investment_to_Salary_Ratio": "Rasio Investasi / Gaji",
    "Balance_to_Salary_Ratio": "Rasio Saldo / Gaji",
    "Credit_Burden_Score": "Skor Beban Kredit",
    "Delay_Severity": "Tingkat Keparahan Keterlambatan",
}


def _safe_float(val: Any) -> float:
    fval = float(val)
    if np.isnan(fval) or np.isinf(fval):
        return 0.0
    return fval


def _extract_shap_matrix(shap_values: Any) -> np.ndarray:
    """Normalize multiclass SHAP output into shape (N, F, C)."""
    if isinstance(shap_values, list):
        return np.stack([np.asarray(v, dtype=np.float32) for v in shap_values], axis=-1)
    arr = np.asarray(shap_values, dtype=np.float32)
    if arr.ndim == 2:
        return arr[..., np.newaxis]
    return arr


def _format_raw_value(val: Any) -> str | float:
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if np.isnan(fval) or np.isinf(fval):
            return 0.0
        return round(fval, 3)
    return str(val)


def _compute_consensus(
    p_mlp: np.ndarray,
    p_tab: np.ndarray,
    p_xgb: np.ndarray,
) -> dict[str, Any]:
    avg_probs = (p_mlp + p_tab + p_xgb) / 3.0
    cons_idx = int(np.argmax(avg_probs))
    cons_label = CLASS_NAMES[cons_idx]

    votes = [
        CLASS_NAMES[int(np.argmax(p_mlp))],
        CLASS_NAMES[int(np.argmax(p_tab))],
        CLASS_NAMES[int(np.argmax(p_xgb))],
    ]
    max_agree = Counter(votes).most_common(1)[0][1]
    if max_agree == 3:
        agreement_label = "3/3 Model Sepakat"
    elif max_agree == 2:
        agreement_label = "2/3 Mayoritas"
    else:
        agreement_label = "Semua Berbeda"

    return {
        "predicted_class": cons_label,
        "confidence": round(_safe_float(avg_probs[cons_idx]), 4),
        "probabilities": {
            cls: round(_safe_float(avg_probs[i]), 4) for i, cls in enumerate(CLASS_NAMES)
        },
        "agreement_count": int(max_agree),
        "agreement_label": agreement_label,
    }


def _generate_insights(
    consensus_label: str,
    consensus_conf: float,
    agreement_label: str,
    shap_items: list[dict[str, Any]],
    engineered: dict[str, float],
) -> list[str]:
    insights: list[str] = []

    pct = consensus_conf * 100.0
    insights.append(
        f"Konsensus soft-voting mengklasifikasikan nasabah sebagai **{consensus_label}** "
        f"dengan keyakinan **{pct:.1f}%** ({agreement_label})."
    )

    pos_drivers = [x for x in shap_items if x["direction"] == "positive"][:2]
    neg_drivers = [x for x in shap_items if x["direction"] == "negative"][:2]

    if pos_drivers:
        names = ", ".join(
            f"{FEATURE_LABELS_ID.get(d['feature'], d['feature'])} ({d['raw_value']})"
            for d in pos_drivers
        )
        insights.append(
            f"Faktor utama yang mendorong prediksi ke kelas {consensus_label} (SHAP XGBoost): {names}."
        )

    if neg_drivers:
        names = ", ".join(
            f"{FEATURE_LABELS_ID.get(d['feature'], d['feature'])} ({d['raw_value']})"
            for d in neg_drivers
        )
        insights.append(f"Faktor penahan / berlawanan terhadap kelas tersebut: {names}.")

    dti = engineered.get("Debt_to_Income_Ratio", 0.0)
    emi_ratio = engineered.get("EMI_to_Salary_Ratio", 0.0)
    delay_sev = engineered.get("Delay_Severity", 0.0)

    if dti > 0.05 or emi_ratio > 0.25 or delay_sev > 250:
        notes: list[str] = []
        if dti > 0.05:
            notes.append(f"rasio utang terhadap pendapatan tahunan {dti * 100:.1f}%")
        if emi_ratio > 0.25:
            notes.append(f"beban cicilan EMI mencapai {emi_ratio * 100:.1f}% gaji bulanan")
        if delay_sev > 250:
            notes.append(f"skor keparahan keterlambatan cukup tinggi ({delay_sev:.0f})")
        insights.append("Indikator risiko terdeteksi: " + "; ".join(notes) + ".")
    else:
        insights.append(
            "Rasio keuangan turunan berada pada batas terkendali (utang, cicilan EMI, dan keterlambatan relatif moderat)."
        )

    return insights


class CreditMLService:
    """Singleton service holding loaded ML models, preprocessor, and SHAP explainer."""

    def __init__(self) -> None:
        self.loaded = False
        self.artifacts_dir: Path | None = None
        self.preprocessor: Any = None
        self.feature_names: list[str] = []
        self.categories_map: dict[str, list[str]] = {}
        self.mlp_model: CreditScoreMLP | None = None
        self.tabnet_model: TabNetClassifier | None = None
        self.xgb_model: XGBClassifier | None = None
        self.shap_explainer: shap.TreeExplainer | None = None
        self.metrics: dict[str, Any] = {}
        self.presets: dict[str, Any] = {}
        self.dataset_df: pd.DataFrame | None = None
        self.dataset_columns: list[str] = []

    def load(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        bundle = joblib.load(artifacts_dir / "preprocessor.joblib")
        self.preprocessor = bundle["preprocessor"]
        self.feature_names = list(bundle["feature_names"])
        self.categories_map = dict(bundle.get("categories_map", {}))

        self.mlp_model = load_mlp(artifacts_dir / "mlp_model.pt", device="cpu")

        tabnet = TabNetClassifier()
        tabnet.load_model(str(artifacts_dir / "tabnet_model.zip"))
        self.tabnet_model = tabnet

        xgb = XGBClassifier()
        xgb.load_model(str(artifacts_dir / "xgb_model.json"))
        self.xgb_model = xgb

        self.shap_explainer = shap.TreeExplainer(self.xgb_model)

        with open(artifacts_dir / "metrics.json", "r", encoding="utf-8") as f:
            self.metrics = json.load(f)
        with open(artifacts_dir / "sample_presets.json", "r", encoding="utf-8") as f:
            self.presets = json.load(f)

        self.loaded = True

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            raise RuntimeError("ML service models are not loaded yet.")

    def _raw_lookup(self, features: dict[str, Any], df_eng: Any, base_feat: str) -> str | float:
        if base_feat in features:
            return _format_raw_value(features[base_feat])
        if base_feat in df_eng.columns:
            return _format_raw_value(df_eng.iloc[0][base_feat])
        return ""

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        assert self.mlp_model is not None
        assert self.tabnet_model is not None
        assert self.xgb_model is not None
        assert self.shap_explainer is not None

        X_one, df_eng = prepare_single_input(features, self.preprocessor)

        engineered = {
            col: round(_safe_float(df_eng.iloc[0][col]), 4) for col in ENGINEERED_FEATURES
        }

        # MLP inference
        t0 = time.perf_counter()
        p_mlp = predict_proba_mlp(self.mlp_model, X_one, device="cpu")[0]
        mlp_ms = (time.perf_counter() - t0) * 1000.0

        # TabNet inference
        t0 = time.perf_counter()
        p_tab = np.asarray(self.tabnet_model.predict_proba(X_one), dtype=np.float32)[0]
        tab_ms = (time.perf_counter() - t0) * 1000.0

        # XGBoost inference
        t0 = time.perf_counter()
        p_xgb = np.asarray(self.xgb_model.predict_proba(X_one), dtype=np.float32)[0]
        xgb_ms = (time.perf_counter() - t0) * 1000.0

        models_out = [
            {
                "key": "mlp",
                "name": "MLP (PyTorch)",
                "predicted_class": CLASS_NAMES[int(np.argmax(p_mlp))],
                "confidence": round(_safe_float(p_mlp.max()), 4),
                "probabilities": {
                    cls: round(_safe_float(p_mlp[i]), 4) for i, cls in enumerate(CLASS_NAMES)
                },
                "latency_ms": round(mlp_ms, 2),
            },
            {
                "key": "tabnet",
                "name": "TabNet",
                "predicted_class": CLASS_NAMES[int(np.argmax(p_tab))],
                "confidence": round(_safe_float(p_tab.max()), 4),
                "probabilities": {
                    cls: round(_safe_float(p_tab[i]), 4) for i, cls in enumerate(CLASS_NAMES)
                },
                "latency_ms": round(tab_ms, 2),
            },
            {
                "key": "xgboost",
                "name": "XGBoost",
                "predicted_class": CLASS_NAMES[int(np.argmax(p_xgb))],
                "confidence": round(_safe_float(p_xgb.max()), 4),
                "probabilities": {
                    cls: round(_safe_float(p_xgb[i]), 4) for i, cls in enumerate(CLASS_NAMES)
                },
                "latency_ms": round(xgb_ms, 2),
            },
        ]

        consensus = _compute_consensus(p_mlp, p_tab, p_xgb)

        # Local SHAP for XGBoost predicted class
        xgb_pred_idx = int(np.argmax(p_xgb))
        raw_shap = self.shap_explainer.shap_values(X_one)
        shap_tensor = _extract_shap_matrix(raw_shap)  # (1, F, C)
        vec_shap = shap_tensor[0, :, min(xgb_pred_idx, shap_tensor.shape[2] - 1)]

        shap_agg: dict[str, float] = {}
        for fname, val in zip(self.feature_names, vec_shap):
            bname = base_feature_name(fname)
            shap_agg[bname] = shap_agg.get(bname, 0.0) + _safe_float(val)

        shap_items = sorted(
            [
                {
                    "feature": feat,
                    "shap_value": round(_safe_float(val), 4),
                    "abs_value": round(abs(_safe_float(val)), 4),
                    "direction": "positive" if val >= 0 else "negative",
                    "raw_value": self._raw_lookup(features, df_eng, feat),
                }
                for feat, val in shap_agg.items()
            ],
            key=lambda x: x["abs_value"],
            reverse=True,
        )[:10]

        # Local TabNet Attention weights
        explain_matrix, _ = self.tabnet_model.explain(X_one)
        att_vec = np.asarray(explain_matrix[0], dtype=np.float32)
        att_agg: dict[str, float] = {}
        for fname, val in zip(self.feature_names, att_vec):
            bname = base_feature_name(fname)
            att_agg[bname] = att_agg.get(bname, 0.0) + max(_safe_float(val), 0.0)

        att_total = sum(att_agg.values())
        if att_total > 0:
            att_norm = {k: v / att_total for k, v in att_agg.items()}
        else:
            att_norm = att_agg

        attention_items = sorted(
            [
                {
                    "feature": feat,
                    "attention_weight": round(_safe_float(weight), 4),
                    "raw_value": self._raw_lookup(features, df_eng, feat),
                }
                for feat, weight in att_norm.items()
            ],
            key=lambda x: x["attention_weight"],
            reverse=True,
        )[:10]

        insights = _generate_insights(
            consensus["predicted_class"],
            consensus["confidence"],
            consensus["agreement_label"],
            shap_items,
            engineered,
        )

        return {
            "models": models_out,
            "consensus": consensus,
            "engineered_features": engineered,
            "xai": {
                "target_class": CLASS_NAMES[xgb_pred_idx],
                "shap_top_features": shap_items,
                "tabnet_attention": attention_items,
            },
            "insights": insights,
        }

    def predict_batch(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        self._ensure_loaded()
        assert self.mlp_model is not None
        assert self.tabnet_model is not None
        assert self.xgb_model is not None

        results: list[dict[str, Any]] = []
        distribution = {cls: 0 for cls in CLASS_NAMES}
        unanimous_count = 0

        for idx, rec in enumerate(records):
            X_one, _ = prepare_single_input(rec, self.preprocessor)
            p_mlp = predict_proba_mlp(self.mlp_model, X_one, device="cpu")[0]
            p_tab = np.asarray(self.tabnet_model.predict_proba(X_one), dtype=np.float32)[0]
            p_xgb = np.asarray(self.xgb_model.predict_proba(X_one), dtype=np.float32)[0]
            cons = _compute_consensus(p_mlp, p_tab, p_xgb)

            distribution[cons["predicted_class"]] += 1
            if cons["agreement_count"] == 3:
                unanimous_count += 1

            results.append(
                {
                    "index": idx + 1,
                    "mlp": CLASS_NAMES[int(np.argmax(p_mlp))],
                    "tabnet": CLASS_NAMES[int(np.argmax(p_tab))],
                    "xgboost": CLASS_NAMES[int(np.argmax(p_xgb))],
                    "consensus": cons["predicted_class"],
                    "confidence": cons["confidence"],
                    "agreement_label": cons["agreement_label"],
                    "probabilities": cons["probabilities"],
                }
            )

        return {
            "results": results,
            "summary": {
                "total": len(results),
                "distribution": distribution,
                "unanimous_count": unanimous_count,
            },
        }

    def _load_dataset_df(self) -> pd.DataFrame:
        if self.dataset_df is not None:
            return self.dataset_df
        gz_path = (
            (self.artifacts_dir / "dataset_100k.csv.gz")
            if self.artifacts_dir is not None
            else (ROOT_DIR / "artifacts" / "dataset_100k.csv.gz")
        )
        csv_fallback = ROOT_DIR / "data" / "train.csv"
        source = gz_path if gz_path.exists() else csv_fallback
        if not source.exists():
            raise FileNotFoundError("Dataset file not found (dataset_100k.csv.gz or data/train.csv).")
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
        df.insert(0, "Row_No", range(1, len(df) + 1))
        self.dataset_df = df
        self.dataset_columns = list(df.columns)
        return df

    def get_dataset_page(
        self,
        page: int = 1,
        page_size: int = 25,
        credit_score: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        df = self._load_dataset_df()
        total_rows = int(len(df))
        filtered = df

        if credit_score and credit_score in {"Poor", "Standard", "Good"}:
            filtered = filtered[filtered["Credit_Score"] == credit_score]

        if search and search.strip():
            q = search.strip().lower()
            search_cols = [
                c
                for c in (
                    "Customer_ID",
                    "Name",
                    "Occupation",
                    "Month",
                    "Credit_Mix",
                    "Type_of_Loan",
                    "Credit_Score",
                    "Payment_Behaviour",
                )
                if c in filtered.columns
            ]
            mask = pd.Series(False, index=filtered.index)
            for col in search_cols:
                mask = mask | filtered[col].str.lower().str.contains(q, regex=False)
            filtered = filtered[mask]

        filtered_rows = int(len(filtered))
        size = max(10, min(100, int(page_size)))
        total_pages = max(1, int(math.ceil(filtered_rows / size)))
        safe_page = max(1, min(total_pages, int(page)))

        start = (safe_page - 1) * size
        end = start + size
        rows = filtered.iloc[start:end].to_dict(orient="records")

        return {
            "total_rows": total_rows,
            "filtered_rows": filtered_rows,
            "page": safe_page,
            "page_size": size,
            "total_pages": total_pages,
            "columns": self.dataset_columns,
            "rows": rows,
        }


ml_service = CreditMLService()
