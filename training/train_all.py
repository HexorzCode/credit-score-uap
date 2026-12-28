"""Train, evaluate, explain (XAI), and export artifacts for MLP, TabNet, and XGBoost."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.models.mlp import predict_proba_mlp, save_mlp, train_mlp
from training.preprocess import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_RAW_FEATURES,
    CLASS_NAMES,
    ENGINEERED_FEATURES,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    MODEL_INPUT_FEATURES,
    NUMERIC_RAW_FEATURES,
    ORDINAL_CATEGORIES,
    RAW_FEATURES,
    add_engineered_features,
    base_feature_name,
    build_preprocessor,
    clean_raw_dataframe,
    extract_feature_names,
)

SEED = 42
DATA_PATH = ROOT_DIR / "data" / "train.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MODEL_COLORS = {
    "mlp": "#2563EB",
    "tabnet": "#7C3AED",
    "xgboost": "#059669",
}
MODEL_LABELS = {
    "mlp": "MLP (PyTorch)",
    "tabnet": "TabNet",
    "xgboost": "XGBoost",
}


def to_native(obj: Any) -> Any:
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return 0.0
        return val
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    return obj


def extract_shap_matrix(shap_values: Any) -> np.ndarray:
    """Normalize multiclass SHAP output into shape (N, F, C)."""
    if isinstance(shap_values, list):
        return np.stack([np.asarray(v, dtype=np.float32) for v in shap_values], axis=-1)
    arr = np.asarray(shap_values, dtype=np.float32)
    if arr.ndim == 2:
        return arr[..., np.newaxis]
    return arr


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    train_time_sec: float,
    inference_ms_per_sample: float,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics."""
    y_pred = np.argmax(y_proba, axis=1)
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")

    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1_score": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc_ovr": float(roc_auc),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "training_time_sec": float(train_time_sec),
        "inference_time_ms": float(inference_ms_per_sample),
    }


def plot_target_distribution(raw_counts: dict[str, int], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    labels = CLASS_NAMES
    values = [raw_counts.get(c, 0) for c in labels]
    colors = ["#EF4444", "#F59E0B", "#10B981"]
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
    total = sum(values)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.012,
            f"{val:,}\n({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Distribusi Kelas Target (Credit_Score)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Jumlah Data")
    ax.set_ylim(0, max(values) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_model_comparison(metrics_by_model: dict[str, dict[str, Any]], save_path: Path) -> None:
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("roc_auc_ovr", "ROC-AUC (OvR)"),
    ]
    model_keys = ["mlp", "tabnet", "xgboost"]
    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    for i, mkey in enumerate(model_keys):
        vals = [metrics_by_model[mkey][mk] for mk, _ in metric_keys]
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            label=MODEL_LABELS[mkey],
            color=MODEL_COLORS[mkey],
            edgecolor="white",
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys], fontsize=10.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Performa Model pada Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_confusion_matrices(metrics_by_model: dict[str, dict[str, Any]], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=140)
    for ax, mkey in zip(axes, ["mlp", "tabnet", "xgboost"]):
        cm = np.array(metrics_by_model[mkey]["confusion_matrix"])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm[r, c]:,}\n({cm_norm[r, c] * 100:.1f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(
            f"{MODEL_LABELS[mkey]}\nAcc: {metrics_by_model[mkey]['accuracy'] * 100:.2f}%",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrix Perbandingan 3 Model (Test Set)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_learning_curves(histories: dict[str, dict[str, list[float]]], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=140)

    # MLP
    mlp_h = histories["mlp"]
    ep = range(1, len(mlp_h["train_loss"]) + 1)
    axes[0].plot(ep, mlp_h["train_loss"], label="Train Loss", color="#2563EB", lw=2)
    axes[0].plot(ep, mlp_h["val_loss"], label="Val Loss", color="#F97316", lw=2)
    axes[0].set_title("MLP (PyTorch) Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)

    # TabNet
    tab_h = histories["tabnet"]
    ep_t = range(1, len(tab_h["loss"]) + 1)
    axes[1].plot(ep_t, tab_h["loss"], label="Train Loss", color="#7C3AED", lw=2)
    axes[1].plot(ep_t, tab_h["val_logloss"], label="Val LogLoss", color="#F97316", lw=2)
    axes[1].set_title("TabNet Loss Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("LogLoss")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.3)

    # XGBoost
    xgb_h = histories["xgboost"]
    it = range(1, len(xgb_h["train_mlogloss"]) + 1)
    axes[2].plot(it, xgb_h["train_mlogloss"], label="Train mlogloss", color="#059669", lw=2)
    axes[2].plot(it, xgb_h["val_mlogloss"], label="Val mlogloss", color="#F97316", lw=2)
    axes[2].set_title("XGBoost Boosting Curve", fontweight="bold")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Multi-class LogLoss")
    axes[2].legend(frameon=False)
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_horizontal_importance(
    items: list[dict[str, Any]],
    title: str,
    xlabel: str,
    color: str,
    save_path: Path,
    top_n: int = 15,
) -> None:
    top = items[:top_n][::-1]
    names = [d["feature"] for d in top]
    values = [d["importance"] for d in top]

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=140)
    ax.barh(names, values, color=color, alpha=0.9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def aggregate_base_importance(
    feature_names: list[str],
    scores: np.ndarray,
) -> list[dict[str, Any]]:
    """Aggregate transformed feature importances back to base human-readable features."""
    agg: dict[str, float] = {}
    for name, val in zip(feature_names, scores):
        bname = base_feature_name(name)
        agg[bname] = agg.get(bname, 0.0) + float(val)
    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    return [{"feature": k, "importance": float(v)} for k, v in ranked]


def pick_sample_presets(
    df_test_clean: pd.DataFrame,
    y_test: np.ndarray,
    probs_mlp: np.ndarray,
    probs_tabnet: np.ndarray,
    probs_xgb: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Select one high-confidence correctly predicted real customer per class from test set."""
    presets: dict[str, dict[str, Any]] = {}
    preset_descriptions = {
        "Poor": "Nasabah berisiko tinggi dengan keterlambatan pembayaran dan rasio utang tinggi.",
        "Standard": "Nasabah dengan profil keuangan moderat dan riwayat kredit campuran.",
        "Good": "Nasabah berisiko rendah dengan histori pembayaran disiplin dan saldo kuat.",
    }

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        pred_mlp = np.argmax(probs_mlp, axis=1)
        pred_tab = np.argmax(probs_tabnet, axis=1)
        pred_xgb = np.argmax(probs_xgb, axis=1)

        mask = (
            (y_test == cls_idx)
            & (pred_mlp == cls_idx)
            & (pred_tab == cls_idx)
            & (pred_xgb == cls_idx)
        )
        # Prefer rows with no NaN across RAW_FEATURES so preset form values are all clean
        complete_mask = df_test_clean[RAW_FEATURES].notna().all(axis=1).to_numpy()
        valid_mask = mask & complete_mask
        if not np.any(valid_mask):
            valid_mask = mask
        if not np.any(valid_mask):
            valid_mask = y_test == cls_idx

        avg_conf = (probs_mlp[:, cls_idx] + probs_tabnet[:, cls_idx] + probs_xgb[:, cls_idx]) / 3.0
        candidate_indices = np.where(valid_mask)[0]
        best_pos = int(candidate_indices[np.argmax(avg_conf[candidate_indices])])
        row = df_test_clean.iloc[best_pos]

        features: dict[str, Any] = {}
        for feat in RAW_FEATURES:
            val = row[feat]
            if feat in CATEGORICAL_RAW_FEATURES:
                features[feat] = str(val)
            else:
                fval = float(val)
                if feat in {
                    "Age",
                    "Num_Bank_Accounts",
                    "Num_Credit_Card",
                    "Interest_Rate",
                    "Num_of_Loan",
                    "Delay_from_due_date",
                    "Num_of_Delayed_Payment",
                    "Num_Credit_Inquiries",
                    "Credit_History_Months",
                }:
                    features[feat] = int(round(fval))
                else:
                    features[feat] = round(fval, 2)

        presets[cls_name] = {
            "label": cls_name,
            "description": preset_descriptions[cls_name],
            "features": features,
            "expected_confidences": {
                "mlp": round(float(probs_mlp[best_pos, cls_idx]), 4),
                "tabnet": round(float(probs_tabnet[best_pos, cls_idx]), 4),
                "xgboost": round(float(probs_xgb[best_pos, cls_idx]), 4),
            },
        }
    return presets


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CREDIT SCORE UAP TRAINING PIPELINE (device={device}) ===")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run training/download_data.py first."
        )

    print("\n[1/7] Loading dataset & computing raw diagnostics...")
    df_raw = pd.read_csv(DATA_PATH, low_memory=False)
    raw_rows, raw_cols = df_raw.shape
    raw_target_counts = {
        k: int(v) for k, v in df_raw["Credit_Score"].value_counts().to_dict().items()
    }
    raw_missing_top = {
        k: int(v)
        for k, v in df_raw.isna().sum().sort_values(ascending=False).head(8).to_dict().items()
        if int(v) > 0
    }
    unique_customers = int(df_raw["Customer_ID"].nunique())
    print(f"  Rows: {raw_rows:,} | Cols: {raw_cols} | Unique customers: {unique_customers:,}")
    print(f"  Target distribution: {raw_target_counts}")

    # Plot target distribution
    plot_target_distribution(raw_target_counts, PLOTS_DIR / "target_distribution.png")

    print("\n[2/7] Cleaning noise & engineering financial features...")
    t_prep = time.perf_counter()
    df_clean = clean_raw_dataframe(df_raw, use_customer_denoise=True)
    df_clean = df_clean[df_clean["Credit_Score"].isin(LABEL_TO_IDX)].reset_index(drop=True)
    df_eng = add_engineered_features(df_clean)
    y_all = df_eng["Credit_Score"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    groups = df_eng["Customer_ID"].to_numpy()
    print(f"  Cleaning + engineering done in {time.perf_counter() - t_prep:.2f}s")

    print("\n[3/7] GroupShuffleSplit by Customer_ID (70/15/15, zero leakage)...")
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss_outer.split(df_eng, y_all, groups=groups))

    temp_groups = groups[temp_idx]
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_rel_idx, test_rel_idx = next(gss_inner.split(df_eng.iloc[temp_idx], y_all[temp_idx], groups=temp_groups))
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    train_cids = set(groups[train_idx])
    val_cids = set(groups[val_idx])
    test_cids = set(groups[test_idx])
    assert len(train_cids & val_cids) == 0, "Customer leakage between train and val!"
    assert len(train_cids & test_cids) == 0, "Customer leakage between train and test!"
    assert len(val_cids & test_cids) == 0, "Customer leakage between val and test!"

    print(
        f"  Train: {len(train_idx):,} ({len(train_cids):,} customers) | "
        f"Val: {len(val_idx):,} ({len(val_cids):,} customers) | "
        f"Test: {len(test_idx):,} ({len(test_cids):,} customers)"
    )

    # Fit preprocessor strictly on training split
    preprocessor = build_preprocessor()
    X_train = np.asarray(
        preprocessor.fit_transform(df_eng.iloc[train_idx][MODEL_INPUT_FEATURES]),
        dtype=np.float32,
    )
    X_val = np.asarray(
        preprocessor.transform(df_eng.iloc[val_idx][MODEL_INPUT_FEATURES]),
        dtype=np.float32,
    )
    X_test = np.asarray(
        preprocessor.transform(df_eng.iloc[test_idx][MODEL_INPUT_FEATURES]),
        dtype=np.float32,
    )
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    feature_names = extract_feature_names(preprocessor)
    print(f"  Transformed feature count: {X_train.shape[1]}")

    # Build valid categories map for frontend dropdowns
    categories_map: dict[str, list[str]] = {
        "Credit_Mix": ORDINAL_CATEGORIES[0],
        "Occupation": sorted(df_eng["Occupation"].dropna().astype(str).unique().tolist()),
        "Payment_of_Min_Amount": sorted(
            df_eng["Payment_of_Min_Amount"].dropna().astype(str).unique().tolist()
        ),
        "Payment_Behaviour": sorted(
            df_eng["Payment_Behaviour"].dropna().astype(str).unique().tolist()
        ),
    }

    # Save preprocessor bundle
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "raw_features": RAW_FEATURES,
            "numeric_raw_features": NUMERIC_RAW_FEATURES,
            "categorical_raw_features": CATEGORICAL_RAW_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
            "all_numeric_features": ALL_NUMERIC_FEATURES,
            "model_input_features": MODEL_INPUT_FEATURES,
            "class_names": CLASS_NAMES,
            "categories_map": categories_map,
        },
        ARTIFACTS_DIR / "preprocessor.joblib",
    )

    # Save compact SHAP background (100 representative train samples)
    rng = np.random.default_rng(SEED)
    bg_indices = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)
    np.save(ARTIFACTS_DIR / "shap_background.npy", X_train[bg_indices])

    # ---------------------------------------------------------
    # MODEL 1: MLP (PyTorch — Regularized)
    # ---------------------------------------------------------
    print("\n[4/7] Training Model 1: MLP (PyTorch, regularized 128-64-32)...")
    t0 = time.perf_counter()
    mlp_model, mlp_history = train_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        num_classes=len(CLASS_NAMES),
        batch_size=512,
        max_epochs=45,
        patience=5,
        lr=8e-4,
        weight_decay=2e-2,
        label_smoothing=0.04,
        input_noise=0.03,
        hidden_dims=(128, 64, 32),
        dropouts=(0.35, 0.30, 0.20),
        seed=SEED,
        device=device,
    )
    mlp_train_time = time.perf_counter() - t0
    save_mlp(mlp_model, ARTIFACTS_DIR / "mlp_model.pt")

    t_inf = time.perf_counter()
    _ = predict_proba_mlp(mlp_model, X_test[:100], batch_size=100, device="cpu")
    mlp_inf_ms = (time.perf_counter() - t_inf) * 1000.0 / 100.0
    probs_mlp_train = predict_proba_mlp(mlp_model, X_train, device="cpu")
    probs_mlp_val = predict_proba_mlp(mlp_model, X_val, device="cpu")
    probs_mlp = predict_proba_mlp(mlp_model, X_test, device="cpu")
    mlp_metrics = evaluate_predictions(y_test, probs_mlp, mlp_train_time, mlp_inf_ms)
    mlp_metrics["train_accuracy"] = float((np.argmax(probs_mlp_train, axis=1) == y_train).mean())
    mlp_metrics["val_accuracy"] = float((np.argmax(probs_mlp_val, axis=1) == y_val).mean())
    mlp_metrics["acc_gap"] = float(mlp_metrics["train_accuracy"] - mlp_metrics["accuracy"])
    best_mlp_idx = max(0, int(mlp_history.get("best_epoch", 1)) - 1)
    mlp_metrics["best_loss_gap"] = float(
        mlp_history["val_loss"][best_mlp_idx] - mlp_history["train_loss"][best_mlp_idx]
    )
    print(
        f"  -> MLP Test | Acc={mlp_metrics['accuracy']:.4f} (tr={mlp_metrics['train_accuracy']:.4f}, gap={mlp_metrics['acc_gap']:+.4f}) | "
        f"Macro F1={mlp_metrics['macro_f1']:.4f} | ROC-AUC={mlp_metrics['roc_auc_ovr']:.4f} | "
        f"loss_gap={mlp_metrics['best_loss_gap']:+.4f} | Time={mlp_train_time:.1f}s"
    )

    # ---------------------------------------------------------
    # MODEL 2: TabNet (Regularized + early stop on val_logloss)
    # ---------------------------------------------------------
    print("\n[5/7] Training Model 2: TabNet (pytorch-tabnet, regularized)...")
    t0 = time.perf_counter()
    tabnet_model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        n_independent=1,
        n_shared=2,
        lambda_sparse=1e-3,
        optimizer_params={"lr": 1.2e-2, "weight_decay": 1e-3},
        scheduler_params={"T_max": 30, "eta_min": 1e-4},
        scheduler_fn=torch.optim.lr_scheduler.CosineAnnealingLR,
        momentum=0.02,
        clip_value=2.0,
        mask_type="entmax",
        seed=SEED,
        verbose=1,
        device_name=device,
    )
    tabnet_model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_val, y_val)],
        eval_name=["val"],
        eval_metric=["accuracy", "logloss"],
        max_epochs=35,
        patience=6,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
    )
    tabnet_train_time = time.perf_counter() - t0
    saved_tabnet_path = tabnet_model.save_model(str(ARTIFACTS_DIR / "tabnet_model"))
    print(f"  Saved TabNet model -> {saved_tabnet_path}")

    tabnet_history = {
        "loss": [float(v) for v in tabnet_model.history["loss"]],
        "val_logloss": [float(v) for v in tabnet_model.history["val_logloss"]],
        "val_accuracy": [float(v) for v in tabnet_model.history["val_accuracy"]],
    }

    t_inf = time.perf_counter()
    _ = tabnet_model.predict_proba(X_test[:100])
    tabnet_inf_ms = (time.perf_counter() - t_inf) * 1000.0 / 100.0
    probs_tabnet_train = np.asarray(tabnet_model.predict_proba(X_train), dtype=np.float32)
    probs_tabnet_val = np.asarray(tabnet_model.predict_proba(X_val), dtype=np.float32)
    probs_tabnet = np.asarray(tabnet_model.predict_proba(X_test), dtype=np.float32)
    tabnet_metrics = evaluate_predictions(y_test, probs_tabnet, tabnet_train_time, tabnet_inf_ms)
    tabnet_metrics["train_accuracy"] = float((np.argmax(probs_tabnet_train, axis=1) == y_train).mean())
    tabnet_metrics["val_accuracy"] = float((np.argmax(probs_tabnet_val, axis=1) == y_val).mean())
    tabnet_metrics["acc_gap"] = float(tabnet_metrics["train_accuracy"] - tabnet_metrics["accuracy"])
    best_tab_idx = int(np.argmin(tabnet_history["val_logloss"]))
    tabnet_metrics["best_loss_gap"] = float(
        tabnet_history["val_logloss"][best_tab_idx] - tabnet_history["loss"][best_tab_idx]
    )
    print(
        f"  -> TabNet Test | Acc={tabnet_metrics['accuracy']:.4f} (tr={tabnet_metrics['train_accuracy']:.4f}, gap={tabnet_metrics['acc_gap']:+.4f}) | "
        f"Macro F1={tabnet_metrics['macro_f1']:.4f} | ROC-AUC={tabnet_metrics['roc_auc_ovr']:.4f} | "
        f"loss_gap={tabnet_metrics['best_loss_gap']:+.4f} | Time={tabnet_train_time:.1f}s"
    )

    # ---------------------------------------------------------
    # MODEL 3: XGBoost (Regularized against customer memorization)
    # ---------------------------------------------------------
    print("\n[6/7] Training Model 3: XGBoost (regularized depth=4, min_child_weight=35)...")
    t0 = time.perf_counter()
    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASS_NAMES),
        n_estimators=800,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.70,
        colsample_bytree=0.65,
        colsample_bylevel=0.75,
        min_child_weight=35,
        gamma=0.4,
        reg_alpha=2.0,
        reg_lambda=10.0,
        tree_method="hist",
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    xgb_train_time = time.perf_counter() - t0
    xgb_model.save_model(str(ARTIFACTS_DIR / "xgb_model.json"))

    evals_res = xgb_model.evals_result()
    xgb_history = {
        "train_mlogloss": [float(v) for v in evals_res["validation_0"]["mlogloss"]],
        "val_mlogloss": [float(v) for v in evals_res["validation_1"]["mlogloss"]],
        "best_iteration": int(xgb_model.best_iteration) if xgb_model.best_iteration is not None else len(evals_res["validation_1"]["mlogloss"]),
    }

    t_inf = time.perf_counter()
    _ = xgb_model.predict_proba(X_test[:100])
    xgb_inf_ms = (time.perf_counter() - t_inf) * 1000.0 / 100.0
    probs_xgb_train = np.asarray(xgb_model.predict_proba(X_train), dtype=np.float32)
    probs_xgb_val = np.asarray(xgb_model.predict_proba(X_val), dtype=np.float32)
    probs_xgb = np.asarray(xgb_model.predict_proba(X_test), dtype=np.float32)
    xgb_metrics = evaluate_predictions(y_test, probs_xgb, xgb_train_time, xgb_inf_ms)
    xgb_metrics["train_accuracy"] = float((np.argmax(probs_xgb_train, axis=1) == y_train).mean())
    xgb_metrics["val_accuracy"] = float((np.argmax(probs_xgb_val, axis=1) == y_val).mean())
    xgb_metrics["acc_gap"] = float(xgb_metrics["train_accuracy"] - xgb_metrics["accuracy"])
    best_xgb_idx = int(xgb_history["best_iteration"])
    xgb_metrics["best_loss_gap"] = float(
        xgb_history["val_mlogloss"][min(best_xgb_idx, len(xgb_history["val_mlogloss"]) - 1)]
        - xgb_history["train_mlogloss"][min(best_xgb_idx, len(xgb_history["train_mlogloss"]) - 1)]
    )
    print(
        f"  -> XGBoost Test | Acc={xgb_metrics['accuracy']:.4f} (tr={xgb_metrics['train_accuracy']:.4f}, gap={xgb_metrics['acc_gap']:+.4f}) | "
        f"Macro F1={xgb_metrics['macro_f1']:.4f} | ROC-AUC={xgb_metrics['roc_auc_ovr']:.4f} | "
        f"loss_gap={xgb_metrics['best_loss_gap']:+.4f} | Time={xgb_train_time:.1f}s (best_iter={xgb_history['best_iteration']})"
    )

    # ---------------------------------------------------------
    # XAI, PRESETS, PLOTS, AND METRICS EXPORT
    # ---------------------------------------------------------
    print("\n[7/7] Computing global XAI (SHAP & TabNet importance), presets, and plots...")
    shap_sample_size = min(1000, len(X_test))
    shap_idx = rng.choice(len(X_test), size=shap_sample_size, replace=False)
    X_shap = X_test[shap_idx]

    explainer = shap.TreeExplainer(xgb_model)
    raw_shap_vals = explainer.shap_values(X_shap)
    shap_tensor = extract_shap_matrix(raw_shap_vals)  # (N, F, C)
    mean_abs_shap_per_feat = np.mean(np.abs(shap_tensor), axis=(0, 2))

    shap_global_transformed = sorted(
        [
            {"feature": name, "importance": float(val)}
            for name, val in zip(feature_names, mean_abs_shap_per_feat)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )
    shap_global_base = aggregate_base_importance(feature_names, mean_abs_shap_per_feat)

    # Per-class SHAP summary (top 12 base features per class)
    shap_per_class: dict[str, list[dict[str, Any]]] = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_mean_abs = np.mean(np.abs(shap_tensor[:, :, cls_idx]), axis=0)
        shap_per_class[cls_name] = aggregate_base_importance(feature_names, cls_mean_abs)[:12]

    tabnet_imp = np.asarray(tabnet_model.feature_importances_, dtype=np.float32)
    tabnet_global_transformed = sorted(
        [
            {"feature": name, "importance": float(val)}
            for name, val in zip(feature_names, tabnet_imp)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )
    tabnet_global_base = aggregate_base_importance(feature_names, tabnet_imp)

    xgb_gain = np.asarray(xgb_model.feature_importances_, dtype=np.float32)
    xgb_global_base = aggregate_base_importance(feature_names, xgb_gain)

    metrics_by_model = {
        "mlp": mlp_metrics,
        "tabnet": tabnet_metrics,
        "xgboost": xgb_metrics,
    }
    histories = {
        "mlp": mlp_history,
        "tabnet": tabnet_history,
        "xgboost": xgb_history,
    }

    # Generate plots
    plot_model_comparison(metrics_by_model, PLOTS_DIR / "model_comparison.png")
    plot_confusion_matrices(metrics_by_model, PLOTS_DIR / "confusion_matrices.png")
    plot_learning_curves(histories, PLOTS_DIR / "learning_curves.png")
    plot_horizontal_importance(
        shap_global_base,
        title="Global SHAP Feature Importance (XGBoost — Mean |SHAP|)",
        xlabel="Mean |SHAP Value|",
        color="#059669",
        save_path=PLOTS_DIR / "shap_summary_xgboost.png",
        top_n=15,
    )
    plot_horizontal_importance(
        tabnet_global_base,
        title="TabNet Attention Feature Importance",
        xlabel="Normalized Feature Importance",
        color="#7C3AED",
        save_path=PLOTS_DIR / "tabnet_feature_importance.png",
        top_n=15,
    )

    # Extract 3 clean demo presets from test set
    presets = pick_sample_presets(
        df_eng.iloc[test_idx].reset_index(drop=True),
        y_test,
        probs_mlp,
        probs_tabnet,
        probs_xgb,
    )
    with open(ARTIFACTS_DIR / "sample_presets.json", "w", encoding="utf-8") as f:
        json.dump(to_native(presets), f, indent=2)

    best_model_key = max(metrics_by_model.keys(), key=lambda k: metrics_by_model[k]["macro_f1"])

    payload = {
        "dataset": {
            "source": "Kaggle — parisrohan/credit-score-classification",
            "url": "https://www.kaggle.com/datasets/parisrohan/credit-score-classification",
            "raw_rows": raw_rows,
            "raw_columns": raw_cols,
            "unique_customers": unique_customers,
            "target_distribution": raw_target_counts,
            "raw_missing_top": raw_missing_top,
            "raw_features_used": len(RAW_FEATURES),
            "engineered_features": ENGINEERED_FEATURES,
            "transformed_features": len(feature_names),
            "split_strategy": "GroupShuffleSplit by Customer_ID (70% train / 15% val / 15% test)",
            "split_sizes": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
            "split_customers": {
                "train": int(len(train_cids)),
                "val": int(len(val_cids)),
                "test": int(len(test_cids)),
            },
        },
        "class_names": CLASS_NAMES,
        "best_model": best_model_key,
        "models": metrics_by_model,
        "histories": histories,
        "xai": {
            "shap_sample_size": int(shap_sample_size),
            "shap_global_base": shap_global_base[:20],
            "shap_global_transformed": shap_global_transformed[:25],
            "shap_per_class": shap_per_class,
            "tabnet_global_base": tabnet_global_base[:20],
            "tabnet_global_transformed": tabnet_global_transformed[:25],
            "xgboost_gain_base": xgb_global_base[:20],
        },
        "categories_map": categories_map,
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_native(payload), f, indent=2)

    print("\n=== TRAINING COMPLETE — TEST SET & GENERALIZATION SUMMARY ===")
    print(
        f"{'Model':<16} {'TrainAcc':>9} {'TestAcc':>9} {'AccGap':>8} {'LossGap':>9} "
        f"{'MacroF1':>9} {'ROC-AUC':>9} {'Time(s)':>8}"
    )
    print("-" * 86)
    for mkey in ["mlp", "tabnet", "xgboost"]:
        m = metrics_by_model[mkey]
        print(
            f"{MODEL_LABELS[mkey]:<16} "
            f"{m['train_accuracy']:>9.4f} "
            f"{m['accuracy']:>9.4f} "
            f"{m['acc_gap']:>+8.4f} "
            f"{m['best_loss_gap']:>+9.4f} "
            f"{m['macro_f1']:>9.4f} "
            f"{m['roc_auc_ovr']:>9.4f} "
            f"{m['training_time_sec']:>8.1f}"
        )
    print(f"\nBest model by Macro F1: {MODEL_LABELS[best_model_key]}")
    print(f"Artifacts saved to: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
