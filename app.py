"""RoadGuard AI Flask application.

Academic scope: classify the severity category of a recorded accident.
This is not a crash-occurrence or real-time road-risk warning system.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from services.data_service import (
    analytics_summary,
    dataset_preview,
    dataset_summary,
    hotspot_map_payload,
    read_csv_safely,
    SOURCE_DATASET_MD5,
    validate_dataset,
)
from services.model_service import load_metrics, model_is_current, predict_one, train_model

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATASET_PATH = DATA_DIR / "road_accidents.csv"
MODEL_PATH = MODEL_DIR / "roadguard_severity_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "model_metrics.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit


def _load_dataset() -> pd.DataFrame | None:
    if not DATASET_PATH.exists():
        return None
    try:
        return read_csv_safely(DATASET_PATH)
    except (ValueError, OSError, pd.errors.ParserError):
        return None


def _page_context(active_page: str, page_title: str) -> dict:
    df = _load_dataset()
    return {
        "active_page": active_page,
        "page_title": page_title,
        "dataset_loaded": df is not None,
        "dataset_rows": int(len(df)) if df is not None else 0,
        "model_trained": model_is_current(MODEL_PATH, METRICS_PATH),
    }


@app.get("/")
def overview():
    return render_template("index.html", **_page_context("overview", "Overview"))


@app.get("/prediction")
def prediction():
    return render_template("prediction.html", **_page_context("prediction", "Severity prediction"))


@app.get("/hotspots")
def hotspots():
    return render_template("hotspots.html", **_page_context("hotspots", "Accident hotspots"))


@app.get("/analytics")
def analytics():
    return render_template("analytics.html", **_page_context("analytics", "Analytics & reports"))


@app.get("/dataset")
def dataset():
    return render_template("dataset.html", **_page_context("dataset", "Dataset explorer"))


@app.get("/model")
def model():
    return render_template("model.html", **_page_context("model", "Model evaluation"))


@app.get("/about")
def about():
    return render_template("about.html", **_page_context("about", "About the project"))


@app.get("/api/health")
def health():
    df = _load_dataset()
    return jsonify({
        "status": "running",
        "dataset_loaded": df is not None,
        "dataset_rows": int(len(df)) if df is not None else 0,
        "model_loaded": model_is_current(MODEL_PATH, METRICS_PATH),
    })


@app.get("/api/dataset/summary")
def dataset_summary_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "No valid dataset loaded. Add data/road_accidents.csv or upload a CSV."})
    return jsonify(dataset_summary(df))


@app.get("/api/dataset/preview")
def dataset_preview_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "Dataset not loaded."}), 404
    return jsonify(dataset_preview(df))


@app.post("/api/dataset/upload")
def upload_dataset():
    uploaded = request.files.get("dataset")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a CSV file first."}), 400
    safe_name = secure_filename(uploaded.filename)
    if not safe_name.lower().endswith(".csv"):
        return jsonify({"error": "Only .csv files are supported."}), 400

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = DATA_DIR / "road_accidents_upload.tmp"
    uploaded.save(temporary_path)
    try:
        df = read_csv_safely(temporary_path)
        missing = validate_dataset(df)
        if missing:
            return jsonify({
                "error": "This file does not match the selected Indian highway dataset schema.",
                "missing_columns": missing,
                "expected_target": "Accident_Severity_C",
            }), 422
        temporary_path.replace(DATASET_PATH)
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        return jsonify({"error": f"Could not read this CSV: {exc}"}), 400
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)

    return jsonify({"message": "Dataset uploaded and validated.", "summary": dataset_summary(df)})


@app.get("/api/analytics")
def analytics_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "Upload the accident CSV to enable analytics."})
    return jsonify({"loaded": True, "summary": analytics_summary(df)})


def _is_reference_dataset_file() -> bool:
    """Return True only for the byte-identical CSV published in the Zenodo record."""
    try:
        # MD5 is used only to identify the published source file, not for security.
        checksum = hashlib.md5(DATASET_PATH.read_bytes(), usedforsecurity=False).hexdigest()
    except OSError:
        return False
    return checksum == SOURCE_DATASET_MD5


@app.get("/api/hotspots")
def hotspots_api():
    df = _load_dataset()
    if df is None:
        return jsonify({
            "loaded": False,
            "available": False,
            "mode": "dataset_missing",
            "message": "Upload or download the accident CSV to open the map.",
            "summary": {},
            "coverage_areas": [],
            "feature_collection": {"type": "FeatureCollection", "features": []},
        }), 404

    filters = {
        "severity": request.args.get("severity", ""),
        "location_type": request.args.get("location_type", ""),
        "roadside": request.args.get("roadside", ""),
    }
    try:
        payload = hotspot_map_payload(
            df,
            reference_dataset=_is_reference_dataset_file(),
            filters=filters,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(payload)


@app.get("/api/model/status")
def model_status_api():
    metrics = load_metrics(METRICS_PATH)
    current = model_is_current(MODEL_PATH, METRICS_PATH)
    return jsonify({
        "trained": current,
        "model_file_present": MODEL_PATH.exists(),
        "metrics": metrics if current else None,
    })


@app.post("/api/model/train")
def train_model_api():
    if not DATASET_PATH.exists():
        return jsonify({"error": "Dataset not found. Upload or download the CSV before training."}), 400
    try:
        metrics = train_model(DATASET_PATH, MODEL_PATH, METRICS_PATH)
        return jsonify({"message": "Model training and held-out evaluation completed.", "metrics": metrics})
    except Exception as exc:  # surfaced as a helpful UI message; detailed traceback remains in server logs
        app.logger.exception("Model training failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/predict")
def predict_api():
    if not model_is_current(MODEL_PATH, METRICS_PATH):
        return jsonify({"error": "The model is missing or uses an older feature mapping. Open Model Evaluation and retrain it before making predictions."}), 503
    payload = request.get_json(silent=True) or {}
    required = [
        "day_of_week", "time_of_accident", "location_type", "chainage_km",
        "roadside", "road_feature", "road_condition", "weather", "vehicle_type",
    ]
    missing = [key for key in required if payload.get(key) in (None, "")]
    if missing:
        return jsonify({"error": "Complete all required fields.", "missing_fields": missing}), 400
    try:
        result = predict_one(payload, MODEL_PATH)
        return jsonify(result)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "The upload is too large. Maximum file size is 12 MB."}), 413


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return render_template("404.html"), 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
