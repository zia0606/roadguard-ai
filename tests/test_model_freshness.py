"""A saved model may only be used with the exact dataset it was trained on."""
from __future__ import annotations

import json
import os
import shutil

import joblib
import pandas as pd
import pytest

import app as app_module
from services import model_service
from services.model_service import (
    TrainingDataError,
    model_freshness,
    model_is_current,
    predict_one,
    train_model,
    trained_categories,
    training_eligibility,
)
from tests.conftest import sha256_of
from tests.helpers import csv_bytes, synthetic_accidents

VALID_PAYLOAD = {
    "day_of_week": 2, "time_of_accident": "18:30", "location_type": 2, "chainage_km": 120.5,
    "roadside": 1, "road_feature": 2, "road_condition": 3, "weather": 1, "vehicle_type": 6,
}


@pytest.fixture
def files(tmp_path, trained_artifacts):
    data, model, metrics = tmp_path / "d.csv", tmp_path / "m.joblib", tmp_path / "r.json"
    shutil.copy(trained_artifacts.data, data)
    shutil.copy(trained_artifacts.model, model)
    shutil.copy(trained_artifacts.metrics, metrics)
    return data, model, metrics


def rewrite_metrics(metrics_path, **changes):
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is KeyError:
            report.pop(key, None)
        else:
            report[key] = value
    metrics_path.write_text(json.dumps(report), encoding="utf-8")


def test_matching_dataset_hash_is_current(files):
    data, model, metrics = files
    result = model_freshness(model, metrics, data)
    assert (result.current, result.reason) == (True, "current")
    assert model_is_current(model, metrics, data) is True


def test_changed_dataset_hash_is_stale(files):
    data, model, metrics = files
    data.write_bytes(csv_bytes(synthetic_accidents(13)))
    result = model_freshness(model, metrics, data)
    assert (result.current, result.reason) == (False, "dataset_changed")


def test_single_byte_change_in_dataset_is_detected(files):
    data, model, metrics = files
    data.write_bytes(data.read_bytes() + b"\n")
    assert model_freshness(model, metrics, data).reason == "dataset_changed"


def test_missing_dataset_is_stale(files, tmp_path):
    _data, model, metrics = files
    assert model_freshness(model, metrics, tmp_path / "gone.csv").reason == "dataset_unavailable"
    assert model_freshness(model, metrics, None).reason == "dataset_unavailable"


@pytest.mark.parametrize("bad", [KeyError, None, "", "not-a-hash", "A" * 64, 12345])
def test_missing_or_malformed_dataset_hash_is_stale(files, bad):
    data, model, metrics = files
    rewrite_metrics(metrics, dataset_sha256=bad)
    assert model_freshness(model, metrics, data).reason == "dataset_hash_missing"


def test_missing_metrics_file_is_stale(files):
    data, model, metrics = files
    metrics.unlink()
    assert model_freshness(model, metrics, data).reason == "metrics_missing"


@pytest.mark.parametrize("content", ["{not json", "", "[1, 2, 3]", '"text"', "null"])
def test_corrupt_or_non_object_metrics_are_stale_without_crashing(files, content):
    data, model, metrics = files
    metrics.write_text(content, encoding="utf-8")
    assert model_freshness(model, metrics, data).reason == "metrics_invalid"


def test_wrong_feature_schema_is_stale(files):
    data, model, metrics = files
    rewrite_metrics(metrics, feature_schema_version="some-other-version")
    assert model_freshness(model, metrics, data).reason == "schema_mismatch"


def test_missing_model_file_is_stale(files):
    data, model, metrics = files
    model.unlink()
    assert model_freshness(model, metrics, data).reason == "model_missing"


def test_report_that_does_not_record_completed_training_is_stale(files):
    data, model, metrics = files
    rewrite_metrics(metrics, trained=False)
    assert model_freshness(model, metrics, data).reason == "training_incomplete"


def test_model_file_that_does_not_match_its_report_is_stale(files):
    data, model, metrics = files
    model.write_bytes(model.read_bytes() + b"tamper")
    assert model_freshness(model, metrics, data).reason == "model_mismatch"


def test_report_without_model_hash_is_stale(files):
    """Reports written before Phase A cannot prove which model file they describe."""
    data, model, metrics = files
    rewrite_metrics(metrics, model_sha256=KeyError)
    assert model_freshness(model, metrics, data).reason == "model_mismatch"


def test_dataset_argument_is_mandatory():
    with pytest.raises(TypeError):
        model_is_current("m", "r")  # type: ignore[call-arg]


def test_training_report_records_environment_and_artifact_identity(files):
    _data, model, metrics = files
    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert report["environment"]["python"] and report["environment"]["scikit_learn"]
    assert report["environment"]["pandas"] and report["environment"]["numpy"]
    assert report["trained_at"].endswith("+00:00")
    assert report["model_sha256"] == sha256_of(model)


# ------------------------------------------------------------------ through the API


def test_stale_model_prediction_is_rejected_with_503(env):
    ok = env.client.post("/api/predict", json=VALID_PAYLOAD)
    assert ok.status_code == 200
    env.data.write_bytes(csv_bytes(synthetic_accidents(13)))  # dataset changed behind the model

    response = env.client.post("/api/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
    assert response.get_json()["reason"] == "dataset_changed"
    assert "predicted_label" not in response.get_json()
    assert env.client.get("/api/model/status").get_json()["trained"] is False
    assert env.client.get("/api/health").get_json()["model_status"] == "dataset_changed"


def test_status_reports_freshness_for_every_failure_reason(env):
    env.metrics.write_text("{broken", encoding="utf-8")
    body = env.client.get("/api/model/status").get_json()
    assert body["trained"] is False and body["metrics"] is None
    assert body["freshness"]["reason"] == "metrics_invalid" and body["model_file_present"] is True


def test_retraining_makes_a_stale_model_current_again(env):
    env.data.write_bytes(csv_bytes(synthetic_accidents(13)))
    assert env.client.get("/api/model/status").get_json()["trained"] is False
    assert env.client.post("/api/model/train").status_code == 200
    assert env.client.get("/api/model/status").get_json()["trained"] is True
    assert env.client.post("/api/predict", json=VALID_PAYLOAD).status_code == 200


# ------------------------------------------------------------------ failed or interrupted retraining


def test_failed_retraining_on_a_new_dataset_does_not_revive_the_old_model(env):
    one_class = synthetic_accidents(6)
    one_class["Accident_Severity_C"] = 1
    env.data.write_bytes(csv_bytes(one_class))
    response = env.client.post("/api/model/train")
    assert response.status_code == 400
    assert env.client.get("/api/model/status").get_json()["freshness"]["reason"] == "dataset_changed"
    assert env.client.post("/api/predict", json=VALID_PAYLOAD).status_code == 503


def test_crash_while_saving_leaves_no_temp_files_and_old_artifacts_intact(files, tmp_path, monkeypatch):
    data, model, metrics = files
    before = (sha256_of(model), sha256_of(metrics))

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(model_service.joblib, "dump", boom)
    with pytest.raises(OSError):
        train_model(data, model, metrics)
    assert (sha256_of(model), sha256_of(metrics)) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.csv", "m.joblib", "r.json"]
    assert model_is_current(model, metrics, data) is True


def test_half_replaced_artifacts_are_detected_as_stale(files, tmp_path, monkeypatch):
    """New model written but the report swap fails: the pair must not look current."""
    data, model, metrics = files
    new_data = tmp_path / "other.csv"
    new_data.write_bytes(csv_bytes(synthetic_accidents(14)))
    real_replace, calls = os.replace, []

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) == 2:  # second swap = the report
            raise OSError("interrupted")
        return real_replace(src, dst)

    monkeypatch.setattr(model_service.os, "replace", flaky_replace)
    with pytest.raises(OSError):
        train_model(new_data, model, metrics)
    monkeypatch.undo()

    assert not [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    # model.joblib is the NEW model but r.json is still the OLD report for data d.csv
    assert model_freshness(model, metrics, data).reason == "model_mismatch"
    assert model_freshness(model, metrics, new_data).reason == "dataset_changed"


def test_concurrent_training_request_is_refused(env):
    assert app_module._TRAIN_LOCK.acquire(blocking=False)
    try:
        assert env.client.post("/api/model/train").status_code == 409
    finally:
        app_module._TRAIN_LOCK.release()


def test_unexpected_training_failure_is_logged_not_leaked(env, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("secret /home/zia/private/path.csv exploded")

    monkeypatch.setattr(app_module, "train_model", boom)
    response = env.client.post("/api/model/train")
    assert response.status_code == 500
    text = response.get_data(as_text=True)
    assert "secret" not in text and "/home/" not in text and "exploded" not in text
    assert not app_module._TRAIN_LOCK.locked()


# ------------------------------------------------------------------ training eligibility and encoding


def test_training_eligibility_is_separate_from_validity(tmp_path):
    ok, _ = training_eligibility(synthetic_accidents(12))
    assert ok is True
    one_class = synthetic_accidents(6)
    one_class["Accident_Severity_C"] = 1
    assert training_eligibility(one_class)[0] is False
    singleton = synthetic_accidents(6).iloc[[0, 6, 12, 18]]  # exactly one row per class
    assert training_eligibility(singleton)[0] is False
    tiny = synthetic_accidents(2)  # 8 rows: 2 per class, but too few for a stratified 80/20 split
    assert training_eligibility(tiny)[0] is False
    with pytest.raises(TrainingDataError):
        train_model_to_nowhere(tiny)


def train_model_to_nowhere(df, tmp=None):
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "x.csv").write_bytes(csv_bytes(df))
    return train_model(d / "x.csv", d / "m.joblib", d / "r.json")


def test_float_coded_categories_train_and_predict_consistently(tmp_path):
    """A blank in a code column makes pandas store it as float; "2.0" must still equal "2"."""
    df = synthetic_accidents(12)
    df["Weather_Conditions_H"] = df["Weather_Conditions_H"].astype("float64")
    df.loc[0, "Weather_Conditions_H"] = None
    data = tmp_path / "x.csv"
    data.write_bytes(csv_bytes(df))
    train_model(data, tmp_path / "m.joblib", tmp_path / "r.json")
    categories = trained_categories(joblib.load(tmp_path / "m.joblib"))
    assert "1" in categories["weather"] and "1.0" not in categories["weather"]
    assert predict_one(VALID_PAYLOAD, tmp_path / "m.joblib")["predicted_label"]
