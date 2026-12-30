import json

import pandas as pd

from services.model_service import build_features, model_is_current, predict_one, train_model
from tests.helpers import synthetic_accidents


def test_feature_engineering_parses_time():
    df = synthetic_accidents(2).head(1)
    features = build_features(df)
    assert list(features.columns) == [
        "day_of_week", "location_type", "roadside", "road_feature", "road_condition",
        "weather", "vehicle_type", "chainage_km", "hour", "minute"
    ]
    assert int(features.iloc[0]["hour"]) == 0
    assert features.iloc[0]["day_of_week"] == "3"


def test_training_saves_model_and_metrics(tmp_path):
    data_path = tmp_path / "accidents.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    source = synthetic_accidents(12)
    source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    source.to_csv(data_path, index=False)

    metrics = train_model(data_path, model_path, metrics_path)
    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["trained"] is True
    assert metrics["raw_rows"] == 49
    assert metrics["duplicate_rows_removed"] == 1
    assert metrics["unique_rows_before_target_filter"] == 48
    assert metrics["rows_used"] == 48
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["majority_baseline"]["accuracy"] <= 1
    assert -1 <= metrics["accuracy_delta_vs_majority"] <= 1
    assert len(metrics["dataset_sha256"]) == 64
    assert metrics["weekday_audit"]["available"] is True
    assert metrics["feature_schema_version"] == "iso-weekday-v1"
    assert model_is_current(model_path, metrics_path, data_path) is True
    assert len(metrics["confusion_matrix"]) == 4
    assert set(metrics["class_labels"]).issubset(metrics["classification_report"])
    for label in metrics["class_labels"]:
        assert {"precision", "recall", "f1-score", "support"}.issubset(metrics["classification_report"][label])

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["target"] == "Accident_Severity_C"

    prediction = predict_one({
        "day_of_week": "2", "time_of_accident": "18:30", "location_type": "2",
        "chainage_km": 180.5, "roadside": "1", "road_feature": "2",
        "road_condition": "3", "weather": "1", "vehicle_type": "6",
    }, model_path)
    assert prediction["predicted_label"] in {"Fatal", "Grievous injury", "Minor injury", "No injury"}
    assert len(prediction["class_probabilities"]) == 4

def test_legacy_model_is_not_considered_current(tmp_path):
    model_path = tmp_path / "legacy.joblib"
    metrics_path = tmp_path / "legacy_metrics.json"
    model_path.write_bytes(b"legacy-model-placeholder")
    metrics_path.write_text(json.dumps({"trained": True, "accuracy": 0.8}), encoding="utf-8")

    assert model_is_current(model_path, metrics_path, tmp_path / "any.csv") is False
