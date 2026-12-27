"""Automated HTTP API tests for backend/app.py using a live uvicorn subprocess."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8765"


def http_json(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def wait_until_ready(timeout_sec: float = 30.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            code, data = http_json("GET", "/health")
            if code == 200 and data.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("FastAPI server failed to become ready in time.")


def main() -> None:
    print("=== FASTAPI BACKEND HTTP TESTS ===")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_until_ready(30.0)

        # 1. /health
        code, health = http_json("GET", "/health")
        assert code == 200 and health["status"] == "ok", f"/health failed: {code} {health}"
        assert all(health["models_loaded"].values()), f"Not all models loaded: {health}"
        print(f"[OK] GET /health -> {health}")

        # 2. /metrics
        code, metrics = http_json("GET", "/metrics")
        assert code == 200, f"/metrics failed: {code}"
        for k in ("mlp", "tabnet", "xgboost"):
            assert k in metrics["models"], f"Missing model {k} in /metrics"
        print(f"[OK] GET /metrics -> best_model={metrics['best_model']}")

        # 3. /presets
        code, presets_payload = http_json("GET", "/presets")
        assert code == 200, f"/presets failed: {code}"
        presets = presets_payload["presets"]
        for cls in ("Poor", "Standard", "Good"):
            assert cls in presets, f"Missing preset {cls}"
        print(f"[OK] GET /presets -> keys={list(presets.keys())}")

        # 4. /predict for all 3 presets
        batch_records = []
        for cls in ("Poor", "Standard", "Good"):
            feats = presets[cls]["features"]
            batch_records.append(feats)
            code, data = http_json("POST", "/predict", feats)
            assert code == 200, f"/predict ({cls}) failed: {code} {data}"
            assert data["consensus"]["predicted_class"] == cls, (
                f"Expected consensus {cls}, got {data['consensus']['predicted_class']}"
            )
            assert len(data["models"]) == 3
            assert len(data["xai"]["shap_top_features"]) == 10
            assert len(data["xai"]["tabnet_attention"]) == 10
            for item in data["xai"]["shap_top_features"]:
                assert not math.isnan(item["shap_value"]), "NaN in SHAP output"
            for item in data["xai"]["tabnet_attention"]:
                assert not math.isnan(item["attention_weight"]), "NaN in TabNet attention"
            assert len(data["insights"]) >= 3
            print(
                f"[OK] POST /predict [{cls}] -> consensus={data['consensus']['predicted_class']} "
                f"({data['consensus']['confidence']:.3f}, {data['consensus']['agreement_label']}) | "
                f"top SHAP={data['xai']['shap_top_features'][0]['feature']} "
                f"({data['xai']['shap_top_features'][0]['shap_value']:+.3f})"
            )

        # 5. /predict-batch
        code, batch = http_json("POST", "/predict-batch", {"records": batch_records})
        assert code == 200, f"/predict-batch failed: {code} {batch}"
        assert batch["summary"]["total"] == 3
        print(f"[OK] POST /predict-batch -> summary={batch['summary']}")

        # 6. /dataset (full 100k pagination + filter)
        code, ds = http_json("GET", "/dataset?page=1&page_size=25")
        assert code == 200, f"/dataset failed: {code} {ds}"
        assert ds["total_rows"] == 100000 and len(ds["rows"]) == 25
        print(
            f"[OK] GET /dataset p1 -> total={ds['total_rows']} pages={ds['total_pages']} cols={len(ds['columns'])}"
        )

        code, dsg = http_json("GET", "/dataset?credit_score=Good&page=2&page_size=10")
        assert code == 200, f"/dataset filter failed: {code} {dsg}"
        assert dsg["filtered_rows"] == 17828
        assert all(row["Credit_Score"] == "Good" for row in dsg["rows"])
        print(
            f"[OK] GET /dataset [Good, p2] -> filtered={dsg['filtered_rows']} rows={len(dsg['rows'])}"
        )
        print("ALL FASTAPI TESTS PASSED.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
