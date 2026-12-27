import app as app_module


def test_all_pages_render(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
    client = app_module.app.test_client()
    for route in ("/", "/prediction", "/hotspots", "/analytics", "/dataset", "/model", "/about"):
        response = client.get(route)
        assert response.status_code == 200, route


def test_health_without_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "DATASET_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing.joblib")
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
    client = app_module.app.test_client()

    analytics = client.get("/analytics").get_data(as_text=True)
    dataset = client.get("/dataset").get_data(as_text=True)
    model = client.get("/model").get_data(as_text=True)

    assert 'id="weekdaysChart"' in analytics
    assert 'id="missingColumnsBody"' in dataset
    assert 'id="classReportBody"' in model
    assert 'id="weekdayAuditMessage"' in dataset
    assert 'id="majorityBaselineAccuracy"' in model
