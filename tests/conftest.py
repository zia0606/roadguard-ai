"""Shared fixtures: every test gets its own data, model and report folders."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import app as app_module
from services.model_service import train_model
from tests.helpers import csv_bytes, synthetic_accidents


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory):
    """Train once on synthetic data; tests copy these files so they can modify them freely."""
    root = tmp_path_factory.mktemp("trained")
    data = root / "road_accidents.csv"
    data.write_bytes(csv_bytes(synthetic_accidents(12)))
    model, metrics = root / "model.joblib", root / "metrics.json"
    train_model(data, model, metrics)
    return SimpleNamespace(data=data, model=model, metrics=metrics)


def _wire(monkeypatch, root: Path) -> SimpleNamespace:
    paths = SimpleNamespace(
        root=root,
        data_dir=root / "data",
        data=root / "data" / "road_accidents.csv",
        model=root / "models" / "model.joblib",
        metrics=root / "reports" / "metrics.json",
    )
    for folder in (paths.data.parent, paths.model.parent, paths.metrics.parent):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_module, "DATASET_PATH", paths.data)
    monkeypatch.setattr(app_module, "MODEL_PATH", paths.model)
    monkeypatch.setattr(app_module, "METRICS_PATH", paths.metrics)
    paths.client = app_module.app.test_client()
    return paths


@pytest.fixture
def env(tmp_path, monkeypatch, trained_artifacts):
    """Isolated app whose official dataset is the synthetic CSV, with a model trained on it."""
    paths = _wire(monkeypatch, tmp_path)
    shutil.copy(trained_artifacts.data, paths.data)
    shutil.copy(trained_artifacts.model, paths.model)
    shutil.copy(trained_artifacts.metrics, paths.metrics)
    return paths


@pytest.fixture
def bare_env(tmp_path, monkeypatch):
    """Isolated app with an official dataset but no trained model."""
    paths = _wire(monkeypatch, tmp_path)
    paths.data.write_bytes(csv_bytes(synthetic_accidents(12)))
    return paths


@pytest.fixture
def empty_env(tmp_path, monkeypatch):
    """Isolated app with nothing on disk."""
    return _wire(monkeypatch, tmp_path)
