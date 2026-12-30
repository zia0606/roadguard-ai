"""Train and run an interpretable baseline severity classifier."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from services.data_service import (
    CATEGORICAL_FIELDS,
    CHAINAGE_COLUMN,
    SEVERITY_LABELS,
    TARGET_COLUMN,
    parse_csv_bytes,
    standardized_weekday_codes,
    validate_dataset,
    weekday_quality_audit,
)
from services.dataset_store import sha256_file, sha256_file_cached
from services.validation import (
    PredictionInputError,
    UnsupportedCategoryError,
    check_supported_categories,
    validate_prediction_payload,
)

log = logging.getLogger(__name__)

CATEGORICAL_FEATURES = [
    "day_of_week", "location_type", "roadside", "road_feature",
    "road_condition", "weather", "vehicle_type",
]
NUMERIC_FEATURES = ["chainage_km", "hour", "minute"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
MODEL_FEATURE_SCHEMA_VERSION = "iso-weekday-v1"


def _category_text(value: Any) -> Any:
    """Canonical text for a categorical value; integer-valued floats become "2", not "2.0".

    Without this, a code column stored as float (for example because it contains
    blanks) would train on "2.0" while prediction requests send "2".
    """
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if math.isfinite(number) and number.is_integer() else text


def build_features(source: pd.DataFrame) -> pd.DataFrame:
    """Convert source columns / prediction form fields into the model feature schema."""
    frame = pd.DataFrame(index=source.index)
    mapping = {field: column for field, (column, _labels) in CATEGORICAL_FIELDS.items()}
    mapping["chainage_km"] = CHAINAGE_COLUMN
    for output, column in mapping.items():
        frame[output] = source[column] if column in source.columns else np.nan

    frame["day_of_week"] = standardized_weekday_codes(source)
    time_values = source.get("Time_of_Accident", pd.Series(index=source.index, dtype="object")).astype("string")
    parts = time_values.str.extract(r"^\s*(\d{1,2}):(\d{1,2})")
    frame["hour"] = pd.to_numeric(parts[0], errors="coerce")
    frame["minute"] = pd.to_numeric(parts[1], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("object").where(frame[column].notna(), np.nan)
        frame[column] = frame[column].map(_category_text)
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[FEATURE_COLUMNS]


def _build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


class TrainingDataError(ValueError):
    """The dataset cannot be used to train a model. The message is safe to show to users."""


def training_eligibility(df: pd.DataFrame, test_size: float = 0.20) -> tuple[bool, str]:
    """Can a stratified model be trained on *df*? Checked separately from upload validity."""
    missing = validate_dataset(df)
    if missing:
        return False, "Dataset is missing required columns: " + ", ".join(missing)
    unique = df.drop_duplicates(keep="first")
    target = pd.to_numeric(unique[TARGET_COLUMN], errors="coerce")
    target = target[target.notna() & target.isin(list(SEVERITY_LABELS))]
    counts = target.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return False, "At least two severity classes with two or more unique rows each are required for stratified testing."
    total = int(len(target))
    n_test = math.ceil(test_size * total)
    n_train = math.floor((1 - test_size) * total)
    if n_test < len(counts) or n_train < len(counts):
        return False, f"{total} unique labelled rows are too few for a stratified {round((1 - test_size) * 100)}/{round(test_size * 100)} split across {len(counts)} classes."
    return True, "The dataset has enough labelled rows and severity classes to train a model."


def _write_json_atomic_text(path: Path, text: str) -> Path:
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    return Path(name)


def train_model(
    dataset_path: str | Path,
    model_path: str | Path,
    metrics_path: str | Path,
    test_size: float = 0.20,
) -> dict[str, Any]:
    dataset_path, model_path, metrics_path = Path(dataset_path), Path(model_path), Path(metrics_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    # Hash and parse the same bytes so the recorded identity is exactly what was trained on.
    dataset_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    df = parse_csv_bytes(dataset_bytes)
    weekday_audit = weekday_quality_audit(df)
    eligible, reason = training_eligibility(df, test_size)
    if not eligible:
        raise TrainingDataError(reason)

    raw_rows = int(len(df))
    duplicate_rows_removed = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()
    unique_rows_before_target_filter = int(len(df))

    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    valid = y.notna() & y.isin(list(SEVERITY_LABELS))
    df = df.loc[valid].copy()
    y = y.loc[valid].astype(int)

    X = build_features(df)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError as exc:
        log.warning("Stratified split failed: %s", exc)
        raise TrainingDataError("The dataset cannot be split into stratified training and test sets.") from exc
    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)

    majority_model = DummyClassifier(strategy="most_frequent")
    majority_model.fit(X_train, y_train)
    majority_predicted = majority_model.predict(X_test)
    majority_baseline = {
        "strategy": "most_frequent",
        "accuracy": round(float(accuracy_score(y_test, majority_predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, majority_predicted)), 4),
        "macro_precision": round(float(precision_score(y_test, majority_predicted, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, majority_predicted, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, majority_predicted, average="macro", zero_division=0)), 4),
    }

    labels = sorted(SEVERITY_LABELS)
    names = [SEVERITY_LABELS[label] for label in labels]
    report = classification_report(
        y_test, predicted, labels=labels, target_names=names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predicted, labels=labels).tolist()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {
        "trained": True,
        "algorithm": "Random Forest Classifier",
        "target": TARGET_COLUMN,
        "feature_schema_version": MODEL_FEATURE_SCHEMA_VERSION,
        "dataset_file": dataset_path.name,
        "dataset_sha256": dataset_sha256,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "weekday_audit": weekday_audit,
        "validation_protocol": "Stratified random 80/20 holdout; random_state=42; exact repeated rows removed before splitting.",
        "majority_baseline": majority_baseline,
        "accuracy_delta_vs_majority": round(float(accuracy_score(y_test, predicted)) - majority_baseline["accuracy"], 4),
        "raw_rows": raw_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "unique_rows_before_target_filter": unique_rows_before_target_filter,
        "excluded_target_rows": int(unique_rows_before_target_filter - len(df)),
        "rows_used": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predicted)), 4),
        "macro_precision": round(float(precision_score(y_test, predicted, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, predicted, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, predicted, average="macro", zero_division=0)), 4),
        "class_labels": names,
        "class_codes": labels,
        "confusion_matrix": matrix,
        "classification_report": report,
        "training_class_distribution": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "features": FEATURE_COLUMNS,
        "notes": [
            "This model classifies severity conditional on an accident record; it does not predict whether a crash will occur.",
            "Exact repeated rows are collapsed before the train/test split to reduce identical-record leakage; the original CSV is preserved.",
            "The source has no unique incident identifier, so exact-duplicate removal is a documented data-quality assumption.",
            "Causes_D and Vehicle_Type_Involved_J_V2 were excluded from the baseline feature set.",
            "Weekday is derived from Date using ISO numbering because source weekday codes are inconsistent across source periods.",
            "The random holdout samples the pooled dataset; no highway-segment ID is available for a leave-one-corridor-out evaluation.",
            "The output is an academic decision-support estimate, not a real-time safety warning.",
        ],
    }

    # Write both artifacts to temporary files first, then swap them in. The report
    # records the model file's SHA-256, so a model/report pair that was only
    # half-replaced is detected as stale instead of being served.
    model_tmp = metrics_tmp = None
    try:
        handle, name = tempfile.mkstemp(dir=model_path.parent, prefix=f".{model_path.name}.", suffix=".tmp")
        os.close(handle)
        model_tmp = Path(name)
        joblib.dump(pipeline, model_tmp)
        metrics["model_sha256"] = sha256_file(model_tmp)
        metrics_tmp = _write_json_atomic_text(metrics_path, json.dumps(metrics, indent=2))
        os.replace(model_tmp, model_path)
        model_tmp = None
        os.replace(metrics_tmp, metrics_path)
        metrics_tmp = None
    finally:
        for leftover in (model_tmp, metrics_tmp):
            if leftover is not None:
                Path(leftover).unlink(missing_ok=True)
    return metrics


def load_metrics(metrics_path: str | Path) -> dict[str, Any] | None:
    """Return the training report, or None if it is missing, unreadable or not a JSON object."""
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


@dataclass(frozen=True)
class ModelFreshness:
    current: bool
    reason: str
    message: str


_FRESHNESS_MESSAGES = {
    "current": "The model was trained on the active dataset.",
    "model_missing": "No trained model file was found.",
    "metrics_missing": "The training report is missing.",
    "metrics_invalid": "The training report could not be read.",
    "training_incomplete": "The training report does not record a completed training run.",
    "schema_mismatch": "The saved model uses an older feature mapping.",
    "dataset_hash_missing": "The training report does not record which dataset the model was trained on.",
    "dataset_unavailable": "There is no active dataset to compare the model against.",
    "dataset_changed": "The active dataset has changed since this model was trained.",
    "model_mismatch": "The model file does not match its training report.",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def model_freshness(model_path: str | Path, metrics_path: str | Path, dataset_path: str | Path | None) -> ModelFreshness:
    """Decide whether the saved model may be used with the active dataset.

    All of these must hold: model file exists; report exists and parses; training
    completed; feature schema matches; the report names a dataset SHA-256; that
    SHA-256 equals the active dataset's; the model file matches the SHA-256 in
    the report. *dataset_path* is required on purpose: omitting it must not be
    a way to skip the dataset check.
    """

    def result(reason: str) -> ModelFreshness:
        return ModelFreshness(reason == "current", reason, _FRESHNESS_MESSAGES[reason])

    model_path, metrics_path = Path(model_path), Path(metrics_path)
    if not model_path.is_file():
        return result("model_missing")
    if not metrics_path.exists():
        return result("metrics_missing")
    metrics = load_metrics(metrics_path)
    if metrics is None:
        return result("metrics_invalid")
    if metrics.get("trained") is not True:
        return result("training_incomplete")
    if metrics.get("feature_schema_version") != MODEL_FEATURE_SCHEMA_VERSION:
        return result("schema_mismatch")
    recorded_dataset = metrics.get("dataset_sha256")
    if not isinstance(recorded_dataset, str) or not _SHA256.match(recorded_dataset):
        return result("dataset_hash_missing")
    if dataset_path is None or not Path(dataset_path).is_file():
        return result("dataset_unavailable")
    try:
        active_hash = sha256_file(Path(dataset_path))
    except OSError:
        return result("dataset_unavailable")
    if active_hash != recorded_dataset:
        return result("dataset_changed")
    recorded_model = metrics.get("model_sha256")
    try:
        model_hash = sha256_file_cached(model_path)
    except OSError:
        return result("model_missing")
    if not isinstance(recorded_model, str) or recorded_model != model_hash:
        return result("model_mismatch")
    return result("current")


def model_is_current(model_path: str | Path, metrics_path: str | Path, dataset_path: str | Path | None) -> bool:
    """True only if the saved model is valid AND was trained on *dataset_path*."""
    return model_freshness(model_path, metrics_path, dataset_path).current


def trained_categories(pipeline: Pipeline) -> dict[str, set[str]]:
    """Category values the fitted encoder saw during training, per categorical feature."""
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["categorical"].named_steps["onehot"]
    return {name: {str(v) for v in values} for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_)}


def predict_one(payload: Any, model_path: str | Path) -> dict[str, Any]:
    """Validate *payload* and classify it.

    Raises PredictionInputError (malformed / out of domain),
    UnsupportedCategoryError (documented code the model never saw) or
    FileNotFoundError (no model). Freshness against the dataset is checked by the caller.
    """
    cleaned = validate_prediction_payload(payload)
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("The model has not been trained yet.")
    pipeline: Pipeline = joblib.load(path)
    check_supported_categories(cleaned, trained_categories(pipeline))
    raw = pd.DataFrame([{
        "Day_of_Week": cleaned["day_of_week"],
        "Time_of_Accident": cleaned["time_of_accident"],
        "Accident_Location_A": cleaned["location_type"],
        CHAINAGE_COLUMN: cleaned["chainage_km"],
        "Accident_Location_A_Chainage_km_RoadSide": cleaned["roadside"],
        "Road_Feature_E": cleaned["road_feature"],
        "Road_Condition_F": cleaned["road_condition"],
        "Weather_Conditions_H": cleaned["weather"],
        "Vehicle_Type_Involved_J_V1": cleaned["vehicle_type"],
    }])
    features = build_features(raw)
    predicted = int(pipeline.predict(features)[0])
    probability_values = pipeline.predict_proba(features)[0]
    probabilities = {
        SEVERITY_LABELS[int(code)]: round(float(probability), 4)
        for code, probability in zip(pipeline.classes_, probability_values)
    }
    return {
        "predicted_code": predicted,
        "predicted_label": SEVERITY_LABELS[predicted],
        "class_probabilities": probabilities,
        "interpretation": "Model class-probability outputs are not calibrated crash probabilities or proof of future outcomes.",
    }
