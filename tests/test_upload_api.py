"""Dataset upload: validation, separate storage, and 'a failed upload changes nothing'."""
from __future__ import annotations

import hashlib
import io
import re

import pytest

import app as app_module
from tests.conftest import sha256_of
from tests.helpers import csv_bytes, synthetic_accidents

HEADER = ",".join(synthetic_accidents(1).columns)


def upload(client, content: bytes, name: str = "data.csv", **kwargs):
    return client.post(
        "/api/dataset/upload",
        data={"dataset": (io.BytesIO(content), name)},
        content_type="multipart/form-data",
        **kwargs,
    )


def snapshot(paths):
    """Everything on disk that an upload could possibly alter."""
    files = {}
    for path in sorted(paths.root.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(paths.root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def good_df(rows_per_class=5):
    return synthetic_accidents(rows_per_class)


# ------------------------------------------------------------------ happy path


def test_valid_upload_is_stored_separately_and_activated(bare_env):
    official_before = sha256_of(bare_env.data)
    df = good_df(5)
    content = csv_bytes(df)

    response = upload(bare_env.client, content, "my accidents.csv")

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["active_dataset"]["kind"] == "upload"
    assert sha256_of(bare_env.data) == official_before  # official file untouched
    stored = list((bare_env.data_dir / "uploads").iterdir())
    assert len(stored) == 1 and re.fullmatch(r"upload_[0-9a-f]{32}\.csv", stored[0].name)
    assert stored[0].read_bytes() == content  # raw rows stored byte-for-byte
    assert (bare_env.data_dir / "active_dataset.json").exists()
    assert not [p for p in bare_env.root.rglob("*") if p.suffix in {".tmp", ".part"}]
    assert body["training"]["eligible"] is True
    assert "retrain" in body["model_note"].lower()

    summary = bare_env.client.get("/api/dataset/summary").get_json()
    assert summary["rows"] == len(df) and summary["active_dataset"]["kind"] == "upload"


def test_duplicates_are_preserved_in_stored_file(bare_env):
    df = good_df(5)
    import pandas as pd
    with_repeat = pd.concat([df, df.iloc[[0, 0, 1]]], ignore_index=True)
    content = csv_bytes(with_repeat)
    assert upload(bare_env.client, content).status_code == 200
    stored = next((bare_env.data_dir / "uploads").iterdir())
    assert stored.read_bytes() == content
    summary = bare_env.client.get("/api/dataset/summary").get_json()
    assert summary["rows"] == len(with_repeat)


@pytest.mark.parametrize("hostile_name", [
    "road_accidents.csv",
    "../data/road_accidents.csv",
    "..\\..\\data\\road_accidents.csv",
    "/etc/passwd.csv",
    "C:\\Windows\\road_accidents.csv",
])
def test_upload_name_can_never_overwrite_official_or_escape(bare_env, hostile_name):
    official_before = sha256_of(bare_env.data)
    before_names = {p.name for p in bare_env.root.rglob("*") if p.is_file()}
    response = upload(bare_env.client, csv_bytes(good_df(5)), hostile_name)
    assert response.status_code == 200
    assert sha256_of(bare_env.data) == official_before
    created = {p for p in bare_env.root.rglob("*") if p.is_file()}
    new_files = [p for p in created if p.name not in before_names]
    assert all(re.fullmatch(r"upload_[0-9a-f]{32}\.csv|active_dataset\.json", p.name) for p in new_files)
    assert all((bare_env.data_dir / "uploads") in p.parents or p.name == "active_dataset.json" for p in new_files)


def test_upload_responses_do_not_leak_server_paths(bare_env):
    response = upload(bare_env.client, b"not,a,valid\n1,2\n")
    assert str(bare_env.root) not in response.get_data(as_text=True)


# ------------------------------------------------------------------ rejected uploads


def _with(df, column, value, row=0):
    out = df.copy()
    out[column] = out[column].astype("object")
    out.loc[row, column] = value
    return csv_bytes(out)


REJECTED = {
    "empty file": (b"", "d.csv", 400),
    "whitespace only": (b"  \n \n", "d.csv", 400),
    "header only": ((HEADER + "\n").encode(), "d.csv", 422),
    "missing required columns": (b"Date,Value\n01/01/2020,1\n", "d.csv", 422),
    "invalid severity code": (_with(good_df(), "Accident_Severity_C", 7), "d.csv", 422),
    "text severity": (_with(good_df(), "Accident_Severity_C", "high"), "d.csv", 422),
    "blank severity": (_with(good_df(), "Accident_Severity_C", None), "d.csv", 422),
    "unsupported weather code": (_with(good_df(), "Weather_Conditions_H", 99), "d.csv", 422),
    "unsupported vehicle code": (_with(good_df(), "Vehicle_Type_Involved_J_V1", 0), "d.csv", 422),
    "unsupported second vehicle": (_with(good_df(), "Vehicle_Type_Involved_J_V2", 77), "d.csv", 422),
    "unsupported road feature": (_with(good_df(), "Road_Feature_E", 5), "d.csv", 422),
    "unsupported location": (_with(good_df(), "Accident_Location_A", 9), "d.csv", 422),
    "fractional code": (_with(good_df(), "Road_Condition_F", 2.5), "d.csv", 422),
    "text in a code column": (_with(good_df(), "Road_Condition_F", "banana"), "d.csv", 422),
    "negative chainage": (_with(good_df(), "Accident_Location_A_Chainage_km", -5), "d.csv", 422),
    "text chainage": (_with(good_df(), "Accident_Location_A_Chainage_km", "far"), "d.csv", 422),
    "impossible time": (_with(good_df(), "Time_of_Accident", "25:99"), "d.csv", 422),
    "wrong extension": (csv_bytes(good_df()), "data.txt", 400),
    "no extension": (csv_bytes(good_df()), "data", 400),
    "binary content": (b"a,b\n\x00\x01\x02\n", "d.csv", 400),
    "zip disguised as csv": (b"PK\x03\x04" + b"\x00" * 50, "d.csv", 400),
    "malformed csv": (b"a,b,c\n1,2,3\n4,5,6,7,8\n", "d.csv", 400),
}


@pytest.mark.parametrize("label", list(REJECTED))
def test_invalid_uploads_are_rejected_and_change_nothing(bare_env, label):
    content, name, expected_status = REJECTED[label]
    before = snapshot(bare_env)

    response = upload(bare_env.client, content, name)

    assert response.status_code == expected_status, (label, response.get_json())
    body = response.get_json()
    assert body["error"]
    assert snapshot(bare_env) == before  # no new file, no manifest, official file identical
    assert not (bare_env.data_dir / "active_dataset.json").exists()
    summary = bare_env.client.get("/api/dataset/summary").get_json()
    assert summary["active_dataset"]["kind"] == "official"


def test_validation_issues_name_the_column_and_examples(bare_env):
    response = upload(bare_env.client, _with(good_df(), "Weather_Conditions_H", 99))
    issue = next(i for i in response.get_json()["issues"] if i["column"] == "Weather_Conditions_H")
    assert issue["code"] == "unsupported_value" and issue["count"] == 1 and "99" in issue["examples"]


def test_no_file_part_is_rejected(bare_env):
    response = bare_env.client.post("/api/dataset/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_oversized_upload_is_rejected_and_changes_nothing(bare_env, monkeypatch):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 2048)
    before = snapshot(bare_env)
    response = upload(bare_env.client, csv_bytes(good_df(40)))
    assert response.status_code == 413
    assert "too large" in response.get_json()["error"].lower()
    assert snapshot(bare_env) == before


def test_failed_upload_leaves_previously_active_upload_untouched(bare_env):
    first = csv_bytes(good_df(5))
    assert upload(bare_env.client, first).status_code == 200
    manifest = (bare_env.data_dir / "active_dataset.json").read_bytes()
    before = snapshot(bare_env)

    assert upload(bare_env.client, _with(good_df(9), "Accident_Severity_C", 7)).status_code == 422
    assert upload(bare_env.client, b"").status_code == 400

    assert (bare_env.data_dir / "active_dataset.json").read_bytes() == manifest
    assert snapshot(bare_env) == before
    summary = bare_env.client.get("/api/dataset/summary").get_json()
    assert summary["rows"] == 20 and summary["active_dataset"]["kind"] == "upload"


def test_second_valid_upload_replaces_active_pointer_but_keeps_older_file(bare_env):
    assert upload(bare_env.client, csv_bytes(good_df(5))).status_code == 200
    assert upload(bare_env.client, csv_bytes(good_df(7))).status_code == 200
    assert len(list((bare_env.data_dir / "uploads").iterdir())) == 2
    assert bare_env.client.get("/api/dataset/summary").get_json()["rows"] == 28


# ------------------------------------------------------------------ separation of descriptive and training validity


def test_missing_values_in_feature_columns_are_warned_not_rejected(bare_env):
    response = upload(bare_env.client, _with(good_df(), "Weather_Conditions_H", None))
    assert response.status_code == 200
    warning = next(w for w in response.get_json()["warnings"] if w["column"] == "Weather_Conditions_H")
    assert warning["code"] == "missing_values" and warning["count"] == 1


def test_single_class_upload_is_valid_for_analytics_but_not_for_training(bare_env):
    df = good_df(6)
    df["Accident_Severity_C"] = 1
    response = upload(bare_env.client, csv_bytes(df))
    assert response.status_code == 200
    assert response.get_json()["training"]["eligible"] is False
    train = bare_env.client.post("/api/model/train")
    assert train.status_code == 400
    assert "severity classes" in train.get_json()["error"]
    assert bare_env.client.get("/api/analytics").get_json()["loaded"] is True


# ------------------------------------------------------------------ the map gate and the model


def test_unrelated_upload_never_enables_the_study_area_map(bare_env):
    assert upload(bare_env.client, csv_bytes(good_df(5))).status_code == 200
    mode = bare_env.client.get("/api/hotspots").get_json()["mode"]
    assert mode != "study_area_coverage"


def test_byte_identical_copy_of_the_reference_file_is_recognised(bare_env, monkeypatch):
    content = csv_bytes(good_df(5))
    monkeypatch.setattr(
        "services.data_service.SOURCE_DATASET_MD5", hashlib.md5(content).hexdigest()
    )
    assert upload(bare_env.client, content).status_code == 200
    assert bare_env.client.get("/api/hotspots").get_json()["mode"] == "study_area_coverage"


def test_upload_invalidates_the_trained_model_immediately(env):
    assert env.client.get("/api/model/status").get_json()["trained"] is True
    assert env.client.get("/api/health").get_json()["model_loaded"] is True

    assert upload(env.client, csv_bytes(good_df(6))).status_code == 200

    status = env.client.get("/api/model/status").get_json()
    assert status["trained"] is False and status["freshness"]["reason"] == "dataset_changed"
    assert status["metrics"] is None and status["model_file_present"] is True
    assert env.client.get("/api/health").get_json()["model_loaded"] is False
    payload = {"day_of_week": 2, "time_of_accident": "18:30", "location_type": 2, "chainage_km": 120.5,
               "roadside": 1, "road_feature": 2, "road_condition": 3, "weather": 1, "vehicle_type": 6}
    assert env.client.post("/api/predict", json=payload).status_code == 503


def test_training_after_upload_uses_the_uploaded_file_and_makes_model_current(env):
    content = csv_bytes(good_df(6))
    assert upload(env.client, content).status_code == 200
    response = env.client.post("/api/model/train")
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["metrics"]["dataset_sha256"] == hashlib.sha256(content).hexdigest()
    assert env.client.get("/api/model/status").get_json()["trained"] is True


def test_all_data_endpoints_use_the_same_active_dataset(bare_env):
    df = good_df(5)
    assert upload(bare_env.client, csv_bytes(df)).status_code == 200
    c = bare_env.client
    assert c.get("/api/dataset/summary").get_json()["rows"] == len(df)
    assert c.get("/api/dataset/preview").get_json()["total_rows"] == len(df)
    assert c.get("/api/analytics").get_json()["summary"]["raw_rows"] == len(df)
    assert c.get("/api/health").get_json()["dataset_rows"] == len(df)
    assert c.get("/api/health").get_json()["dataset_source"] == "upload"
    assert c.get("/api/hotspots").get_json()["summary"]["raw_records"] == len(df)
    assert c.get("/dataset").status_code == 200 and c.get("/model").status_code == 200
