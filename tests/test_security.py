"""Local request security: same-origin policy for writes, debug off by default, no leaked errors."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

import app as app_module
from tests.conftest import sha256_of
from tests.helpers import csv_bytes, synthetic_accidents

LOCAL = "http://127.0.0.1:5000"
FOREIGN = "http://evil.example"
VALID_PREDICTION = {
    "day_of_week": 2, "time_of_accident": "18:30", "location_type": 2, "chainage_km": 120.5,
    "roadside": 1, "road_feature": 2, "road_condition": 3, "weather": 1, "vehicle_type": 6,
}


def upload(client, headers=None, content=None):
    return client.post(
        "/api/dataset/upload",
        data={"dataset": (io.BytesIO(content or csv_bytes(synthetic_accidents(5))), "d.csv")},
        content_type="multipart/form-data",
        headers=headers or {},
        base_url=LOCAL,  # a server really listening on 127.0.0.1:5000
    )


def disk_state(paths):
    return sorted((str(p.relative_to(paths.root)), sha256_of(p)) for p in paths.root.rglob("*") if p.is_file())


# ------------------------------------------------------------------ same-origin policy


@pytest.mark.parametrize("origin", [LOCAL, "http://localhost:5000", LOCAL + "/", "HTTP://127.0.0.1:5000"])
def test_same_origin_upload_is_accepted(bare_env, origin):
    assert upload(bare_env.client, {"Origin": origin}).status_code == 200


def test_same_origin_train_is_accepted(env):
    response = env.client.post("/api/model/train", headers={"Origin": LOCAL, "Sec-Fetch-Site": "same-origin"}, base_url=LOCAL)
    assert response.status_code == 200


def test_foreign_origin_upload_is_rejected_and_nothing_changes(bare_env):
    before = disk_state(bare_env)
    response = upload(bare_env.client, {"Origin": FOREIGN})
    assert response.status_code == 403
    assert response.get_json()["code"] == "cross_origin_blocked"
    assert disk_state(bare_env) == before
    assert not (bare_env.data_dir / "uploads").exists()


def test_foreign_origin_training_is_rejected_and_does_not_run(env, monkeypatch):
    ran = []
    monkeypatch.setattr(app_module, "train_model", lambda *a, **k: ran.append(1))
    before = disk_state(env)
    response = env.client.post("/api/model/train", headers={"Origin": FOREIGN})
    assert response.status_code == 403 and not ran
    assert disk_state(env) == before


def test_foreign_origin_prediction_post_is_rejected(env):
    assert env.client.post("/api/predict", json=VALID_PREDICTION, headers={"Origin": FOREIGN}).status_code == 403


@pytest.mark.parametrize("origin", [
    "null",                                  # sandboxed iframes, file://, redirects
    "http://127.0.0.1:5001",                 # another local port is another origin
    "http://127.0.0.1",                      # default port 80
    "https://127.0.0.1:5000",                # wrong scheme
    "http://127.0.0.1:5000.evil.example",    # look-alike suffix
    "http://evil.example/http://127.0.0.1:5000",
    "http://localhost.evil.example:5000",
    "",                                      # present but empty
])
def test_lookalike_and_odd_origins_are_rejected(bare_env, origin):
    assert upload(bare_env.client, {"Origin": origin}).status_code == 403


def test_origin_is_not_trusted_just_because_it_matches_the_host_header(bare_env):
    """DNS-rebinding style: Host and Origin agree on a hostile name."""
    client = app_module.app.test_client()
    response = client.post(
        "/api/dataset/upload",
        base_url=FOREIGN,
        headers={"Origin": FOREIGN},
        data={"dataset": (io.BytesIO(csv_bytes(synthetic_accidents(5))), "d.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 403
    assert not (bare_env.data_dir / "uploads").exists()


@pytest.mark.parametrize("site", ["cross-site", "same-site", "Cross-Site"])
def test_fetch_metadata_rejects_non_same_origin_even_without_origin_header(bare_env, site):
    assert upload(bare_env.client, {"Sec-Fetch-Site": site}).status_code == 403


def test_fetch_metadata_cross_site_overrides_a_trusted_looking_origin(bare_env):
    assert upload(bare_env.client, {"Origin": LOCAL, "Sec-Fetch-Site": "cross-site"}).status_code == 403


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_fetch_metadata_same_origin_and_user_initiated_are_accepted(bare_env, site):
    assert upload(bare_env.client, {"Sec-Fetch-Site": site}).status_code == 200


def test_requests_without_origin_headers_are_allowed_for_cli_and_scripts(bare_env):
    """Documented policy: curl, scripts and the test client send neither header."""
    assert upload(bare_env.client).status_code == 200


def test_trusted_origins_can_be_configured_and_do_not_come_from_the_request(bare_env, monkeypatch):
    monkeypatch.setenv("ROADGUARD_TRUSTED_ORIGINS", "http://roadguard.test:8080, http://other.test")
    assert upload(bare_env.client, {"Origin": "http://roadguard.test:8080"}).status_code == 200
    assert upload(bare_env.client, {"Origin": "http://other.test"}).status_code == 200
    assert upload(bare_env.client, {"Origin": LOCAL}).status_code == 403  # default no longer trusted


def test_origin_of_the_port_the_server_is_really_listening_on_is_trusted(bare_env):
    """Running on another port (flask run -p 8000, ROADGUARD_PORT unset) must not lock the UI out."""
    ok = upload(bare_env.client, {"Origin": "http://127.0.0.1:8123"}, None)  # helper pins :5000 ...
    assert ok.status_code == 403                                             # ... so :8123 is foreign there
    response = bare_env.client.post(
        "/api/dataset/upload", base_url="http://127.0.0.1:8123", headers={"Origin": "http://127.0.0.1:8123"},
        data={"dataset": (io.BytesIO(csv_bytes(synthetic_accidents(5))), "d.csv")}, content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert upload(bare_env.client, {"Origin": "http://localhost:5000"}).status_code == 200


def test_the_listening_port_trusts_only_loopback_names_never_the_host_header(bare_env):
    for host in ("evil.example", "127.0.0.1.evil.example", "localhost.evil.example"):
        response = bare_env.client.post(
            "/api/dataset/upload", base_url=f"http://{host}:8123", headers={"Origin": f"http://{host}:8123"},
            data={"dataset": (io.BytesIO(csv_bytes(synthetic_accidents(5))), "d.csv")}, content_type="multipart/form-data",
        )
        assert response.status_code == 403, host
    assert not (bare_env.data_dir / "uploads").exists()


def test_rejection_message_explains_how_to_fix_a_legitimate_mismatch(bare_env):
    body = upload(bare_env.client, {"Origin": FOREIGN}).get_json()
    assert "ROADGUARD_TRUSTED_ORIGINS" in body["hint"] and body["code"] == "cross_origin_blocked"


def test_trusted_origins_follow_the_configured_port(monkeypatch):
    monkeypatch.setenv("ROADGUARD_PORT", "5055")
    assert app_module.trusted_origins() == {"http://127.0.0.1:5055", "http://localhost:5055"}


def test_reads_are_not_blocked_and_no_cors_headers_are_ever_added(empty_env):
    response = empty_env.client.get("/api/health", headers={"Origin": FOREIGN})
    assert response.status_code == 200
    assert not [h for h in response.headers.keys() if h.lower().startswith("access-control-")]
    post = empty_env.client.post("/api/model/train", headers={"Origin": LOCAL})
    assert not [h for h in post.headers.keys() if h.lower().startswith("access-control-")]


def test_preflight_gets_no_cors_approval(empty_env):
    response = empty_env.client.options(
        "/api/model/train",
        headers={"Origin": FOREIGN, "Access-Control-Request-Method": "POST"},
    )
    assert "Access-Control-Allow-Origin" not in response.headers


# ------------------------------------------------------------------ debug and binding


def test_debug_is_off_by_default():
    assert app_module.run_options({})["debug"] is False
    assert app_module.app.debug is False


def test_flask_debug_variable_alone_does_not_enable_the_debugger():
    assert app_module.run_options({"FLASK_DEBUG": "1", "FLASK_ENV": "development"})["debug"] is False


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), ("On", True), ("0", False), ("", False), ("no", False), ("maybe", False)])
def test_debug_is_an_explicit_roadguard_opt_in(value, expected):
    assert app_module.run_options({"ROADGUARD_DEBUG": value})["debug"] is expected


def test_server_binds_to_loopback_only_even_when_debug_is_on():
    for environ in ({}, {"ROADGUARD_DEBUG": "1"}, {"ROADGUARD_HOST": "0.0.0.0", "HOST": "0.0.0.0"}):
        assert app_module.run_options(environ)["host"] == "127.0.0.1"


@pytest.mark.parametrize("port", ["abc", "0", "70000", "-1", ""])
def test_invalid_port_falls_back_to_default(port):
    assert app_module.run_options({"ROADGUARD_PORT": port})["port"] == 5000


def test_source_never_hard_codes_debug_true():
    source = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "debug=True" not in source.replace(" ", "")


# ------------------------------------------------------------------ public errors


SECRET = "SECRET-DETAIL /home/zia/private/dataset.csv Traceback"


def assert_safe(response, status):
    text = response.get_data(as_text=True)
    assert response.status_code == status, text
    assert "SECRET-DETAIL" not in text and "/home/zia" not in text and "Traceback" not in text


@pytest.mark.parametrize("endpoint, target", [
    ("/api/dataset/summary", "dataset_summary"),
    ("/api/analytics", "analytics_summary"),
    ("/api/dataset/preview", "dataset_preview"),
    ("/api/hotspots", "hotspot_map_payload"),
])
def test_unexpected_exceptions_in_get_endpoints_are_generic(env, monkeypatch, endpoint, target):
    def boom(*_a, **_k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(app_module, target, boom)
    response = env.client.get(endpoint)
    assert_safe(response, 500)
    assert response.get_json()["error"]


def test_unexpected_exception_during_prediction_is_generic(env, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(app_module, "predict_one", boom)
    assert_safe(env.client.post("/api/predict", json=VALID_PREDICTION), 500)


def test_unexpected_exception_on_a_page_is_generic(env, monkeypatch):
    monkeypatch.setattr(app_module, "_page_context", lambda *_a: (_ for _ in ()).throw(RuntimeError(SECRET)))
    assert_safe(env.client.get("/model"), 500)


def test_corrupt_dataset_file_is_reported_without_internals(empty_env):
    empty_env.data.write_bytes(b"a,b,c\n1,2,3\n4,5,6,7,8\n")  # tokenizer error
    response = empty_env.client.get("/api/dataset/summary")
    assert response.status_code == 200 and response.get_json()["loaded"] is False
    assert str(empty_env.root) not in response.get_data(as_text=True)


def test_wrong_method_on_api_is_json_not_html(empty_env):
    response = empty_env.client.get("/api/predict")
    assert response.status_code == 405 and response.get_json()["error"]
