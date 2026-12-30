"""RoadGuard AI Flask application.

Academic scope: classify the severity category of a recorded accident.
This is not a crash-occurrence or real-time road-risk warning system.

Local-security policy (documented in README.md):
* the server binds to 127.0.0.1 only and runs with debug OFF unless
  ROADGUARD_DEBUG=1 is set deliberately;
* state-changing requests (POST/PUT/PATCH/DELETE) must be same-origin: a request
  with an Origin header outside the trusted local origins, or with
  Sec-Fetch-Site other than same-origin/none, is rejected with 403;
* requests that send neither header (curl, scripts, the pytest client) are
  allowed, because cross-site request forgery needs a browser and browsers
  always send at least one of them on a POST;
* public error responses never include exception text, paths or stack traces.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from flask import Flask, g, has_request_context, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from services.data_service import (
    TARGET_COLUMN,
    analytics_summary,
    dataset_preview,
    dataset_summary,
    MapFilterError,
    hotspot_map_payload,
    parse_csv_bytes,
    read_csv_safely,
)
from services.dataset_store import ActiveDataset, DatasetStore
from services.model_service import (
    ModelFreshness,
    TrainingDataError,
    load_metrics,
    model_freshness,
    predict_one,
    train_model,
    training_eligibility,
)
from services.validation import PredictionInputError, UnsupportedCategoryError, validate_upload_frame

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATASET_PATH = DATA_DIR / "road_accidents.csv"  # official verified source; uploads never write here
MODEL_PATH = MODEL_DIR / "roadguard_severity_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "model_metrics.json"

HOST = "127.0.0.1"
DEFAULT_PORT = 5000
MAX_REPORTED_ISSUES = 25
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit
_TRAIN_LOCK = threading.Lock()


# --------------------------------------------------------------------------- configuration


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def run_options(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Host/port/debug for app.run. Debug is opt-in via ROADGUARD_DEBUG only."""
    environ = os.environ if environ is None else environ
    try:
        port = int(environ.get("ROADGUARD_PORT", DEFAULT_PORT))
        if not 1 <= port <= 65535:
            raise ValueError
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    return {"host": HOST, "port": port, "debug": _truthy(environ.get("ROADGUARD_DEBUG"))}


# FLASK_DEBUG alone must not switch the interactive debugger on.
app.debug = run_options()["debug"]


def trusted_origins(environ: Mapping[str, str] | None = None, server_port: int | None = None) -> set[str]:
    """Origins allowed to make state-changing requests.

    ROADGUARD_TRUSTED_ORIGINS (comma-separated) replaces the defaults entirely. Otherwise the
    trusted origins are http://127.0.0.1 and http://localhost on the configured port and on
    *server_port*, the port the server socket is really listening on. Neither is ever taken
    from the request's Host header, which a remote page can influence.
    """
    environ = os.environ if environ is None else environ
    configured = environ.get("ROADGUARD_TRUSTED_ORIGINS", "")
    items = [item.strip().rstrip("/").lower() for item in configured.split(",") if item.strip()]
    if items:
        return set(items)
    ports = {run_options(environ)["port"]}
    if server_port:
        ports.add(server_port)
    return {f"http://{host}:{port}" for port in ports for host in ("127.0.0.1", "localhost")}


def _listening_port() -> int | None:
    """Port of the server socket (WSGI SERVER_PORT), not derived from the Host header."""
    try:
        port = int(request.environ.get("SERVER_PORT", ""))
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


@app.before_request
def reject_cross_origin_writes():
    if request.method in SAFE_METHODS:
        return None
    site = request.headers.get("Sec-Fetch-Site")
    if site is not None and site.lower() not in {"same-origin", "none"}:
        return _cross_origin_response()
    origin = request.headers.get("Origin")
    if origin is not None and origin.strip().rstrip("/").lower() not in trusted_origins(server_port=_listening_port()):
        return _cross_origin_response()
    return None


def _cross_origin_response():
    app.logger.warning("Rejected cross-origin %s %s (Origin=%r)", request.method, request.path, request.headers.get("Origin"))
    return jsonify({
        "error": "Cross-origin requests are not allowed for this action.",
        "code": "cross_origin_blocked",
        "hint": "Open RoadGuard at http://127.0.0.1:<port> or http://localhost:<port> of the running server. "
                "To allow another address, set ROADGUARD_TRUSTED_ORIGINS (see README).",
    }), 403


# --------------------------------------------------------------------------- dataset access


def _store() -> DatasetStore:
    # The store lives next to the official CSV, so everything follows DATASET_PATH.
    return DatasetStore(DATASET_PATH)


def _active_dataset() -> ActiveDataset | None:
    """The one dataset every page, API and model operation uses (cached per request)."""
    if has_request_context():
        if "active_dataset" not in g:
            g.active_dataset = _store().active()
        return g.active_dataset
    return _store().active()


def _load_dataset() -> pd.DataFrame | None:
    active = _active_dataset()
    if active is None:
        return None
    try:
        return read_csv_safely(active.path)
    except (ValueError, OSError):
        return None


def _model_freshness() -> ModelFreshness:
    active = _active_dataset()
    return model_freshness(MODEL_PATH, METRICS_PATH, active.path if active else None)


def _page_context(active_page: str, page_title: str) -> dict:
    df = _load_dataset()
    return {
        "active_page": active_page,
        "page_title": page_title,
        "dataset_loaded": df is not None,
        "dataset_rows": int(len(df)) if df is not None else 0,
        "model_trained": _model_freshness().current,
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
    active = _active_dataset()
    freshness = _model_freshness()
    return jsonify({
        "status": "running",
        "dataset_loaded": df is not None,
        "dataset_rows": int(len(df)) if df is not None else 0,
        "dataset_source": active.kind if active else None,
        "model_loaded": freshness.current,
        "model_status": freshness.reason,
    })


@app.get("/api/dataset/summary")
def dataset_summary_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "No valid dataset loaded. Add data/road_accidents.csv or upload a CSV."})
    summary = dataset_summary(df)
    active = _active_dataset()
    summary["active_dataset"] = active.public() if active else None
    return jsonify(summary)


@app.get("/api/dataset/preview")
def dataset_preview_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "Dataset not loaded."}), 404
    return jsonify(dataset_preview(df))


def _upload_error(message: str, status: int = 400, **extra: Any):
    return jsonify({"error": message, **extra}), status


@app.post("/api/dataset/upload")
def upload_dataset():
    """Validate an uploaded CSV in memory; store it separately only if it passes.

    The official CSV is never written. A rejected upload changes nothing on disk.
    """
    uploaded = request.files.get("dataset")
    if uploaded is None or not uploaded.filename:
        return _upload_error("Choose a CSV file first.")
    display_name = os.path.basename(uploaded.filename.replace("\\", "/"))
    if not display_name.lower().endswith(".csv"):
        return _upload_error("Only .csv files are supported.")

    data = uploaded.read()
    if not data.strip():
        return _upload_error("The file is empty.")
    if b"\x00" in data or data.startswith(b"PK\x03\x04"):
        return _upload_error("The file does not look like a plain-text CSV.")
    try:
        df = parse_csv_bytes(data)
    except pd.errors.EmptyDataError:
        return _upload_error("The file has no readable CSV content.")
    except (ValueError, pd.errors.ParserError) as exc:
        app.logger.info("Upload rejected, CSV could not be parsed: %s", exc)
        return _upload_error("The file could not be parsed as CSV. Check the delimiter, quoting and that every row has the same number of fields.")

    check = validate_upload_frame(df)
    if not check.ok:
        if check.missing_columns:
            message = "This file does not match the selected Indian highway dataset schema."
        else:
            message = "The file was rejected because it has no data rows or contains values outside the documented codebooks."
        return _upload_error(
            message, 422,
            issues=check.errors[:MAX_REPORTED_ISSUES],
            missing_columns=check.missing_columns,
            expected_target=TARGET_COLUMN,
        )

    try:
        dataset = _store().save_upload(data, display_name)
    except OSError:
        app.logger.exception("Could not store the uploaded dataset")
        return _upload_error("The dataset could not be saved. Nothing was changed.", 500)
    g.active_dataset = dataset

    eligible, reason = training_eligibility(df)
    return jsonify({
        "message": "Dataset uploaded and validated. It is now the active dataset; the original dataset file was not changed.",
        "summary": {**dataset_summary(df), "active_dataset": dataset.public()},
        "active_dataset": dataset.public(),
        "warnings": check.warnings[:MAX_REPORTED_ISSUES],
        "training": {"eligible": eligible, "message": reason},
        "model_note": "Any previously trained model was built on a different dataset and is no longer used. Retrain it in Model evaluation.",
    })


@app.get("/api/analytics")
def analytics_api():
    df = _load_dataset()
    if df is None:
        return jsonify({"loaded": False, "message": "Upload the accident CSV to enable analytics."})
    return jsonify({"loaded": True, "summary": analytics_summary(df)})


def _is_reference_dataset_file() -> bool:
    """True only if the ACTIVE dataset is byte-identical to the CSV published in the Zenodo record.

    An unrelated upload therefore never enables the checksum-gated study-area map.
    """
    active = _active_dataset()
    return bool(active and active.source_verified)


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
    except MapFilterError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(payload)


@app.get("/api/model/status")
def model_status_api():
    freshness = _model_freshness()
    return jsonify({
        "trained": freshness.current,
        "model_file_present": MODEL_PATH.exists(),
        "metrics": load_metrics(METRICS_PATH) if freshness.current else None,
        "freshness": {"current": freshness.current, "reason": freshness.reason, "message": freshness.message},
    })


@app.post("/api/model/train")
def train_model_api():
    active = _active_dataset()
    if active is None:
        return jsonify({"error": "Dataset not found. Upload or download the CSV before training."}), 400
    if not _TRAIN_LOCK.acquire(blocking=False):
        return jsonify({"error": "Training is already running. Wait for it to finish."}), 409
    try:
        metrics = train_model(active.path, MODEL_PATH, METRICS_PATH)
        return jsonify({"message": "Model training and held-out evaluation completed.", "metrics": metrics})
    except TrainingDataError as exc:  # messages are written by this project and contain no paths
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError:
        return jsonify({"error": "Dataset not found. Upload or download the CSV before training."}), 400
    except Exception:  # detail goes to the server log only
        app.logger.exception("Model training failed")
        return jsonify({"error": "Model training failed. See the server log for details."}), 500
    finally:
        _TRAIN_LOCK.release()


@app.post("/api/predict")
def predict_api():
    freshness = _model_freshness()
    if not freshness.current:
        return jsonify({
            "error": f"The model is not ready: {freshness.message} Open Model Evaluation and retrain it before making predictions.",
            "reason": freshness.reason,
        }), 503
    payload = request.get_json(silent=True)
    try:
        return jsonify(predict_one(payload, MODEL_PATH))
    except PredictionInputError as exc:
        return jsonify({
            "error": "Some inputs are missing or invalid.",
            "errors": exc.errors,
            "missing_fields": [e["field"] for e in exc.errors if e.get("code") == "missing"],
        }), 400
    except UnsupportedCategoryError as exc:
        return jsonify({
            "error": "A selected value is documented but was never seen in the training data, so the model cannot estimate it.",
            "errors": exc.errors,
        }), 422
    except FileNotFoundError:
        return jsonify({"error": "The model is not ready. Open Model Evaluation and retrain it before making predictions.", "reason": "model_missing"}), 503
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "The prediction could not be completed. See the server log for details."}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "The upload is too large. Maximum file size is 12 MB."}), 413


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return render_template("404.html"), 404


@app.errorhandler(HTTPException)
def http_error(error: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify({"error": f"{error.name}."}), error.code or 500
    return error


@app.errorhandler(Exception)
def unexpected_error(_error):
    app.logger.exception("Unhandled error on %s %s", request.method, request.path)
    if request.path.startswith("/api/"):
        return jsonify({"error": "An internal error occurred. See the server log for details."}), 500
    return "Internal server error.", 500


if __name__ == "__main__":
    options = run_options()
    if options["debug"]:
        print("WARNING: ROADGUARD_DEBUG is on. The interactive debugger is enabled; use it only on this machine.")
    app.run(**options)
