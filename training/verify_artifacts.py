"""End-to-end verification of all trained model artifacts and XAI pipelines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import shap
from pytorch_tabnet.tab_model import TabNetClassifier
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.models.mlp import load_mlp, predict_proba_mlp
from training.preprocess import CLASS_NAMES, prepare_single_input

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

REQUIRED_FILES = [
    ARTIFACTS_DIR / "preprocessor.joblib",
    ARTIFACTS_DIR / "mlp_model.pt",
    ARTIFACTS_DIR / "tabnet_model.zip",
    ARTIFACTS_DIR / "xgb_model.json",
    ARTIFACTS_DIR / "metrics.json",
    ARTIFACTS_DIR / "sample_presets.json",
    ARTIFACTS_DIR / "shap_background.npy",
    PLOTS_DIR / "target_distribution.png",
    PLOTS_DIR / "model_comparison.png",
    PLOTS_DIR / "confusion_matrices.png",
    PLOTS_DIR / "learning_curves.png",
    PLOTS_DIR / "shap_summary_xgboost.png",
    PLOTS_DIR / "tabnet_feature_importance.png",
]


def main() -> None:
    print("=== VERIFYING ARTIFACTS ===")
    missing = [str(p) for p in REQUIRED_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artifact(s):\n" + "\n".join(missing))
    for p in REQUIRED_FILES:
        size_kb = p.stat().st_size / 1024.0
        print(f"  [OK] {p.relative_to(ROOT_DIR)} ({size_kb:,.1f} KB)")

    print("\n=== RELOADING MODELS ON CPU ===")
    bundle = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    preprocessor = bundle["preprocessor"]
    feature_names = bundle["feature_names"]

    mlp_model = load_mlp(ARTIFACTS_DIR / "mlp_model.pt", device="cpu")
    print("  [OK] MLP loaded on CPU")

    tabnet_model = TabNetClassifier()
    tabnet_model.load_model(str(ARTIFACTS_DIR / "tabnet_model.zip"))
    print("  [OK] TabNet loaded on CPU")

    xgb_model = XGBClassifier()
    xgb_model.load_model(str(ARTIFACTS_DIR / "xgb_model.json"))
    print("  [OK] XGBoost loaded on CPU")

    with open(ARTIFACTS_DIR / "sample_presets.json", "r", encoding="utf-8") as f:
        presets = json.load(f)
    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    explainer = shap.TreeExplainer(xgb_model)

    print("\n=== SINGLE-ROW INFERENCE & XAI CHECK ON PRESETS ===")
    for preset_name, preset in presets.items():
        X_one, _ = prepare_single_input(preset["features"], preprocessor)
        assert X_one.shape == (1, len(feature_names)), f"Bad shape: {X_one.shape}"
        assert not np.isnan(X_one).any(), f"NaN detected in transformed input for {preset_name}"

        p_mlp = predict_proba_mlp(mlp_model, X_one, device="cpu")[0]
        p_tab = np.asarray(tabnet_model.predict_proba(X_one), dtype=np.float32)[0]
        p_xgb = np.asarray(xgb_model.predict_proba(X_one), dtype=np.float32)[0]

        for mname, probs in [("MLP", p_mlp), ("TabNet", p_tab), ("XGBoost", p_xgb)]:
            total = float(probs.sum())
            assert abs(total - 1.0) < 1e-3, f"{mname} probs do not sum to 1: {total}"
            assert not np.isnan(probs).any(), f"{mname} returned NaN"

        # SHAP check on 1 sample
        sv = explainer.shap_values(X_one)
        if isinstance(sv, list):
            sv_arr = np.stack([np.asarray(v, dtype=np.float32) for v in sv], axis=-1)
        else:
            sv_arr = np.asarray(sv, dtype=np.float32)
        assert not np.isnan(sv_arr).any(), "SHAP returned NaN"

        # TabNet explain check on 1 sample
        explain_mat, _ = tabnet_model.explain(X_one)
        assert not np.isnan(explain_mat).any(), "TabNet explain returned NaN"

        print(
            f"  Preset [{preset_name}] -> "
            f"MLP: {CLASS_NAMES[int(np.argmax(p_mlp))]} ({p_mlp.max():.3f}) | "
            f"TabNet: {CLASS_NAMES[int(np.argmax(p_tab))]} ({p_tab.max():.3f}) | "
            f"XGBoost: {CLASS_NAMES[int(np.argmax(p_xgb))]} ({p_xgb.max():.3f}) | "
            f"SHAP shape={sv_arr.shape}, TabNet mask shape={explain_mat.shape}"
        )

    print("\n=== SAVED METRICS SUMMARY (TEST SET) ===")
    print(f"{'Model':<12} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>12} {'ROC-AUC':>10} {'Train (s)':>10} {'Inf (ms)':>10}")
    print("-" * 78)
    for key in ["mlp", "tabnet", "xgboost"]:
        m = metrics["models"][key]
        print(
            f"{key.upper():<12} "
            f"{m['accuracy']:>10.4f} "
            f"{m['macro_f1']:>10.4f} "
            f"{m['weighted_f1']:>12.4f} "
            f"{m['roc_auc_ovr']:>10.4f} "
            f"{m['training_time_sec']:>10.1f} "
            f"{m['inference_time_ms']:>10.3f}"
        )
    print(f"\nBest model: {metrics['best_model'].upper()}")
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
