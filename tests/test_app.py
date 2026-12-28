import app as app_module


def test_all_pages_render(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app_module, "METRICS_PATH", tmp_path / "missing_metrics.json")
    client = app_module.app.test_client()
    for route in ("/", "/prediction", "/hotspots", "/analytics", "/dataset", "/model", "/about"):
        response = client.get(route)
        assert response.status_code == 200, route


def test_health_without_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app_module, "METRICS_PATH", tmp_path / "missing_metrics.json")
    response = app_module.app.test_client().get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["dataset_loaded"] is False
    assert response.get_json()["model_loaded"] is False


def test_train_endpoint_requires_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    response = app_module.app.test_client().post("/api/model/train")
    assert response.status_code == 400


def test_research_insight_components_render(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app_module, "METRICS_PATH", tmp_path / "missing_metrics.json")
    client = app_module.app.test_client()

    analytics = client.get("/analytics").get_data(as_text=True)
    dataset = client.get("/dataset").get_data(as_text=True)
    model = client.get("/model").get_data(as_text=True)

    assert 'id="weekdaysChart"' in analytics
    assert 'id="missingColumnsBody"' in dataset
    assert 'id="classReportBody"' in model
    assert 'id="weekdayAuditMessage"' in dataset
    assert 'id="majorityBaselineAccuracy"' in model

def test_legacy_model_is_not_reported_as_trained_or_used(monkeypatch, tmp_path):
    model_path = tmp_path / "legacy.joblib"
    metrics_path = tmp_path / "legacy_metrics.json"
    model_path.write_bytes(b"legacy-model-placeholder")
    metrics_path.write_text('{"trained": true, "accuracy": 0.8}', encoding="utf-8")

    monkeypatch.setattr(app_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(app_module, "METRICS_PATH", metrics_path)
    client = app_module.app.test_client()

    status = client.get("/api/model/status").get_json()
    assert status["trained"] is False
    assert status["model_file_present"] is True
    assert status["metrics"] is None

    prediction = client.post("/api/predict", json={
        "day_of_week": "1", "time_of_accident": "18:30", "location_type": "2",
        "chainage_km": 180.5, "roadside": "1", "road_feature": "2",
        "road_condition": "3", "weather": "1", "vehicle_type": "6",
    })
    assert prediction.status_code == 503
    assert "older feature mapping" in prediction.get_json()["error"]


def test_hotspots_api_returns_filtered_coordinate_clusters(monkeypatch, tmp_path):
    from tests.helpers import synthetic_accidents

    df = synthetic_accidents(2)
    df["Latitude"] = 18.5000
    df["Longitude"] = 73.8000
    monkeypatch.setattr(app_module, "_load_dataset", lambda: df)
    monkeypatch.setattr(app_module, "_is_reference_dataset_file", lambda: False)
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "not-the-reference.csv")

    client = app_module.app.test_client()
    response = client.get("/api/hotspots?severity=1")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["mode"] == "incident_coordinates"
    assert payload["filters_applied"] == {"severity": 1}
    assert payload["summary"]["mappable_incident_rows"] == 2
    assert payload["summary"]["map_clusters"] == 1


def test_hotspots_api_rejects_invalid_map_filter(monkeypatch, tmp_path):
    from tests.helpers import synthetic_accidents

    df = synthetic_accidents(2)
    df["Latitude"] = 18.5000
    df["Longitude"] = 73.8000
    monkeypatch.setattr(app_module, "_load_dataset", lambda: df)
    monkeypatch.setattr(app_module, "_is_reference_dataset_file", lambda: False)
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "not-the-reference.csv")

    response = app_module.app.test_client().get("/api/hotspots?severity=9")

    assert response.status_code == 400
    assert "Unsupported severity" in response.get_json()["error"]


def test_hotspots_page_renders_leaflet_map_and_scope_legend(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(app_module, "METRICS_PATH", tmp_path / "missing_metrics.json")

    response = app_module.app.test_client().get("/hotspots")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'id="accidentCoverageMap"' in page
    assert "leaflet@1.9.4/dist/leaflet.css" in page
    assert "leaflet@1.9.4/dist/leaflet.js" in page
    assert "legend-fatal" in page
    assert "legend-no-injury" in page


def test_hotspots_api_reports_dataset_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")

    response = app_module.app.test_client().get("/api/hotspots")

    assert response.status_code == 404
    payload = response.get_json()
    assert payload["loaded"] is False
    assert payload["mode"] == "dataset_missing"
    assert payload["coverage_areas"] == []
