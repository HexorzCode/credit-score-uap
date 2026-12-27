"""FastAPI application for Credit Score Classification (MLP, TabNet, XGBoost + XAI)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.ml_service import ml_service
from backend.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    CustomerFeatures,
    PredictResponse,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
ML_API_KEY = os.getenv("ML_API_KEY", "").strip()
CORS_ORIGINS_RAW = os.getenv("CORS_ORIGINS", "*").strip()
CORS_ORIGINS = [o.strip() for o in CORS_ORIGINS_RAW.split(",") if o.strip()] or ["*"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ml_service.load(ARTIFACTS_DIR)
    yield


app = FastAPI(
    title="Credit Score Classification API",
    description="API inferensi & Explainable AI (SHAP + TabNet Attention) untuk model MLP, TabNet, dan XGBoost.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False if CORS_ORIGINS == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: str = Header(default="")) -> None:
    if ML_API_KEY and x_api_key != ML_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing x-api-key header.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if ml_service.loaded else "loading",
        "models_loaded": {
            "mlp": ml_service.mlp_model is not None,
            "tabnet": ml_service.tabnet_model is not None,
            "xgboost": ml_service.xgb_model is not None,
        },
        "best_model": ml_service.metrics.get("best_model"),
        "feature_count": len(ml_service.feature_names),
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    if not ml_service.loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")
    return ml_service.metrics


@app.get("/presets")
def get_presets() -> dict[str, Any]:
    if not ml_service.loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded yet.")
    return {
        "presets": ml_service.presets,
        "categories_map": ml_service.categories_map,
    }


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
def predict(payload: CustomerFeatures) -> dict[str, Any]:
    return ml_service.predict_one(payload.model_dump())


@app.post(
    "/predict-batch",
    response_model=BatchPredictResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
    records = [item.model_dump() for item in payload.records]
    return ml_service.predict_batch(records)


@app.get("/dataset")
def get_dataset(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=10, le=100),
    credit_score: str | None = Query(default=None),
    search: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return ml_service.get_dataset_page(
            page=page,
            page_size=page_size,
            credit_score=credit_score,
            search=search,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
