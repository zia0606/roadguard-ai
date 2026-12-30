"""/api/predict must reject malformed or out-of-domain input and never return a 500 for it."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest

from services.data_service import CATEGORICAL_FIELDS
from services.model_service import CATEGORICAL_FEATURES, predict_one
from services.validation import PREDICTION_FIELDS, PredictionInputError, validate_prediction_payload

VALID = {
    "day_of_week": 2, "time_of_accident": "18:30", "location_type": 2, "chainage_km": 120.5,
    "roadside": 1, "road_feature": 2, "road_condition": 3, "weather": 1, "vehicle_type": 6,
}


def post(env, payload):
    return env.client.post("/api/predict", json=payload)


def fields_in(response):
    return {e["field"] for e in response.get_json()["errors"]}


def test_valid_payload_returns_a_classification(env):
    response = post(env, VALID)
    assert response.status_code == 200
    body = response.get_json()
    assert body["predicted_label"] in {"Fatal", "Grievous injury", "Minor injury", "No injury"}
    assert set(body["class_probabilities"]) == {"Fatal", "Grievous injury", "Minor injury", "No injury"}


def test_form_style_string_codes_are_accepted(env):
    form_like = {**VALID, "day_of_week": "2", "location_type": "2", "roadside": "1",
                 "road_feature": "2", "road_condition": "3", "weather": "1", "vehicle_type": "6"}
    assert post(env, form_like).status_code == 200


INVALID_VALUES = {
    "day_of_week": [0, 8, 99, -1, "banana", 2.5, True, [1], {"a": 1}, "1e3", "٢", "1\n2", "١"],
    "time_of_accident": ["99:99", "24:00", "23:60", "7:05", "18:30:15", "abc", 1830, True, "18-30", " 18:30", "18:30\n", "١٨:٣٠", ["18:30"]],
    "location_type": [0, 4, 99, "x", 1.5],
    "chainage_km": [-1, -0.001, -500, "abc", "180.5", True, [], {}, 1e999],
    "roadside": [0, 3, "left", 1.2],
    "road_feature": [0, 5, 99, "two"],
    "road_condition": [0, 9, 99, "sharp"],
    "weather": [0, 13, 99, "rain"],
    "vehicle_type": [0, 16, 99, "banana", 6.5],
}


@pytest.mark.parametrize("field", list(INVALID_VALUES))
def test_each_field_rejects_every_invalid_value(env, field):
    for bad in INVALID_VALUES[field]:
        response = post(env, {**VALID, field: bad})
        assert response.status_code == 400, (field, bad, response.get_json())
        assert field in fields_in(response), (field, bad)
        assert "predicted_label" not in response.get_json()


@pytest.mark.parametrize("field", PREDICTION_FIELDS)
def test_each_missing_field_is_reported(env, field):
    payload = {k: v for k, v in VALID.items() if k != field}
    response = post(env, payload)
    assert response.status_code == 400
    assert response.get_json()["missing_fields"] == [field]


@pytest.mark.parametrize("field", PREDICTION_FIELDS)
@pytest.mark.parametrize("blank", [None, "", "   "])
def test_blank_values_count_as_missing(env, field, blank):
    response = post(env, {**VALID, field: blank})
    assert response.status_code == 400 and field in response.get_json()["missing_fields"]


@pytest.mark.parametrize("raw", ['{"chainage_km": NaN}', '{"chainage_km": Infinity}', '{"chainage_km": -Infinity}'])
def test_nan_and_infinity_in_json_are_rejected(env, raw):
    body = raw[:-1] + ", " + ", ".join(f'"{k}": {_json(v)}' for k, v in VALID.items() if k != "chainage_km") + "}"
    response = env.client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 400 and "chainage_km" in fields_in(response)


def _json(value):
    import json
    return json.dumps(value)


@pytest.mark.parametrize("body, content_type", [
    ("[1, 2, 3]", "application/json"),
    ("[]", "application/json"),
    ('"just a string"', "application/json"),
    ("42", "application/json"),
    ("true", "application/json"),
    ("null", "application/json"),
    ("", "application/json"),
    ("{not valid json", "application/json"),
    ('{"day_of_week": 1}', "text/plain"),
    (None, None),
])
def test_non_object_or_unparseable_bodies_are_400_not_500(env, body, content_type):
    kwargs = {}
    if body is not None:
        kwargs = {"data": body, "content_type": content_type}
    response = env.client.post("/api/predict", **kwargs)
    assert response.status_code == 400, response.get_data(as_text=True)
    assert "body" in fields_in(response) or "missing_fields" in response.get_json()
    assert "Traceback" not in response.get_data(as_text=True)


def test_unexpected_fields_are_rejected(env):
    response = post(env, {**VALID, "vehicle_type_2": 3, "admin": True})
    assert response.status_code == 400
    assert {"vehicle_type_2", "admin"} <= fields_in(response)


def test_all_problems_are_reported_together(env):
    response = post(env, {**VALID, "day_of_week": 99, "weather": 0, "time_of_accident": "nope"})
    assert fields_in(response) == {"day_of_week", "weather", "time_of_accident"}


def test_error_messages_name_the_allowed_codes(env):
    message = next(e["message"] for e in post(env, {**VALID, "day_of_week": 9}).get_json()["errors"])
    assert "1 (Monday)" in message and "7 (Sunday)" in message


# ---------------------------------------------------- documented codes the model never saw


@pytest.mark.parametrize("field, code", [
    ("location_type", 3),   # "Unallocated": in the codebook, absent from training data
    ("vehicle_type", 11),   # absent from the synthetic training data
    ("vehicle_type", 13),   # "Objects": documented but not a V1 value in the real source either
])
def test_documented_but_unseen_categories_are_refused_not_silently_encoded(env, field, code):
    response = post(env, {**VALID, field: code})
    assert response.status_code == 422
    error = response.get_json()["errors"][0]
    assert error["field"] == field and error["code"] == "unsupported_category"
    assert "predicted_label" not in response.get_json()


def test_codes_seen_in_training_still_work(env):
    assert post(env, {**VALID, "vehicle_type": 10, "location_type": 1}).status_code == 200


# ---------------------------------------------------- unit level


def test_validator_returns_clean_values():
    cleaned = validate_prediction_payload({**VALID, "day_of_week": " 3 ", "chainage_km": 7})
    assert cleaned["day_of_week"] == 3 and cleaned["chainage_km"] == 7.0 and isinstance(cleaned["chainage_km"], float)


def test_predict_one_validates_by_itself(trained_artifacts):
    with pytest.raises(PredictionInputError) as caught:
        predict_one({**VALID, "weather": 99}, trained_artifacts.model)
    assert caught.value.errors[0]["field"] == "weather"
    with pytest.raises(PredictionInputError):
        predict_one([VALID], trained_artifacts.model)


def test_stale_model_takes_precedence_over_input_validation(env):
    env.metrics.write_text("{}", encoding="utf-8")
    assert env.client.post("/api/predict", json={}).status_code == 503


# ---------------------------------------------------- one source of truth for codebooks


def test_model_features_and_codebook_table_cover_the_same_fields():
    assert set(CATEGORICAL_FIELDS) == set(CATEGORICAL_FEATURES)
    assert set(PREDICTION_FIELDS) == set(CATEGORICAL_FIELDS) | {"time_of_accident", "chainage_km"}


def test_prediction_form_options_match_the_codebooks():
    """The form is hand-written HTML; this keeps it from drifting away from the validator."""
    html = (Path(__file__).resolve().parent.parent / "templates" / "prediction.html").read_text(encoding="utf-8")
    for field, (_column, labels) in CATEGORICAL_FIELDS.items():
        match = re.search(rf'<select[^>]*name="{field}"[^>]*>(.*?)</select>', html, re.S)
        assert match, f"no <select name={field}> in prediction.html"
        offered = {int(v) for v in re.findall(r'<option value="(\d+)"', match.group(1))}
        assert offered == set(labels), (field, offered ^ set(labels))
