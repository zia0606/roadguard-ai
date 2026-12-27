"""Train and run an interpretable baseline severity classifier."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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
    SEVERITY_LABELS,
    TARGET_COLUMN,
    read_csv_safely,
    standardized_weekday_codes,
    validate_dataset,
    weekday_quality_audit,
)

CATEGORICAL_FEATURES = [
    "day_of_week", "location_type", "roadside", "road_feature",
    "road_condition", "weather", "vehicle_type",
]
NUMERIC_FEATURES = ["chainage_km", "hour", "minute"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
MODEL_FEATURE_SCHEMA_VERSION = "iso-weekday-v1"


def build_features(source: pd.DataFrame) -> pd.DataFrame:
    """Convert source columns / prediction form fields into the model feature schema."""
    frame = pd.DataFrame(index=source.index)
    mapping = {
        "day_of_week": "Day_of_Week",
        "location_type": "Accident_Location_A",
        "roadside": "Accident_Location_A_Chainage_km_RoadSide",
        "road_feature": "Road_Feature_E",
        "road_condition": "Road_Condition_F",
        "weather": "Weather_Conditions_H",
        "vehicle_type": "Vehicle_Type_Involved_J_V1",
        "chainage_km": "Accident_Location_A_Chainage_km",
    }
    for output, column in mapping.items():
        frame[output] = source[column] if column in source.columns else np.nan

    frame["day_of_week"] = standardized_weekday_codes(source)
    time_values = source.get("Time_of_Accident", pd.Series(index=source.index, dtype="object")).astype("string")
    parts = time_values.str.extract(r"^\s*(\d{1,2}):(\d{1,2})")
    frame["hour"] = pd.to_numeric(parts[0], errors="coerce")
    frame["minute"] = pd.to_numeric(parts[1], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("object").where(frame[column].notna(), np.nan)
        frame[column] = frame[column].map(lambda value: str(value).strip() if pd.notna(value) else np.nan)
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


def train_model(
    dataset_path: str | Path,
    model_path: str | Path,
    metrics_path: str | Path,
    test_size: float = 0.20,
) -> dict[str, Any]:
    dataset_path, model_path, metrics_path = Path(dataset_path), Path(model_path), Path(metrics_path)
    df = read_csv_safely(dataset_path)
    weekday_audit = weekday_quality_audit(df)
    missing = validate_dataset(df)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    raw_rows = int(len(df))
    duplicate_rows_removed = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()
    unique_rows_before_target_filter = int(len(df))

    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    valid = y.notna() & y.isin(list(SEVERITY_LABELS))
    df = df.loc[valid].copy()
    y = y.loc[valid].astype(int)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("At least two severity classes with two or more rows each are required for stratified testing.")

    X = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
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
    joblib.dump(pipeline, model_path)

    metrics: dict[str, Any] = {
        "trained": True,
        "algorithm": "Random Forest Classifier",
        "target": TARGET_COLUMN,
        "feature_schema_version": MODEL_FEATURE_SCHEMA_VERSION,
        "dataset_file": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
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
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    return metrics


def load_metrics(metrics_path: str | Path) -> dict[str, Any] | None:
    path = Path(metrics_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def model_is_current(model_path: str | Path, metrics_path: str | Path) -> bool:
    """Check that a saved model was trained with the active feature schema."""
    if not Path(model_path).exists():
        return False
    metrics = load_metrics(metrics_path)
    return bool(
        metrics
        and metrics.get("trained") is True
        and metrics.get("feature_schema_version") == MODEL_FEATURE_SCHEMA_VERSION
    )


def predict_one(payload: dict[str, Any], model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError("The model has not been trained yet.")
    pipeline: Pipeline = joblib.load(path)
    raw = pd.DataFrame([{
        "Day_of_Week": payload.get("day_of_week"),
        "Time_of_Accident": payload.get("time_of_accident"),
        "Accident_Location_A": payload.get("location_type"),
        "Accident_Location_A_Chainage_km": payload.get("chainage_km"),
        "Accident_Location_A_Chainage_km_RoadSide": payload.get("roadside"),
        "Road_Feature_E": payload.get("road_feature"),
        "Road_Condition_F": payload.get("road_condition"),
        "Weather_Conditions_H": payload.get("weather"),
        "Vehicle_Type_Involved_J_V1": payload.get("vehicle_type"),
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
