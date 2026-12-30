"""The active-dataset pointer is server-controlled and re-validated on every read."""
from __future__ import annotations

import json
import os

import pytest

from services import dataset_store
from services.dataset_store import DatasetStore, sha256_file
from tests.helpers import csv_bytes, synthetic_accidents

DATA = csv_bytes(synthetic_accidents(5))
OTHER = csv_bytes(synthetic_accidents(6))


@pytest.fixture
def store(tmp_path):
    official = tmp_path / "data" / "road_accidents.csv"
    official.parent.mkdir()
    official.write_bytes(DATA)
    return DatasetStore(official)


def manifest(store):
    return json.loads(store.manifest_path.read_text(encoding="utf-8"))


def test_default_is_the_official_dataset(store):
    active = store.active()
    assert active.kind == "official" and active.path == store.official_path
    assert active.sha256 == sha256_file(store.official_path) and active.warning is None


def test_no_dataset_at_all_gives_none(tmp_path):
    assert DatasetStore(tmp_path / "nothing.csv").active() is None


def test_official_is_only_marked_verified_when_checksum_matches(store, monkeypatch):
    assert store.active().source_verified is False
    import hashlib
    monkeypatch.setattr("services.data_service.SOURCE_DATASET_MD5", hashlib.md5(DATA).hexdigest())
    assert store.active().source_verified is True


def test_save_upload_uses_generated_name_and_never_touches_official(store):
    official_hash = sha256_file(store.official_path)
    active = store.save_upload(OTHER, "../../etc/road_accidents.csv")

    assert active.kind == "upload" and active.path.parent == store.upload_dir
    assert active.path.name.startswith("upload_") and active.path != store.official_path
    assert active.path.read_bytes() == OTHER
    assert sha256_file(store.official_path) == official_hash
    assert manifest(store)["active"]["sha256"] == sha256_file(active.path)
    assert "/" not in active.label and ".." not in active.label
    assert not [p for p in store.official_path.parent.rglob("*") if p.suffix == ".tmp"]
    assert "path" not in active.public() and str(store.upload_dir) not in json.dumps(active.public())


def test_every_upload_gets_a_unique_file(store):
    first = store.save_upload(OTHER, "a.csv")
    second = store.save_upload(OTHER, "a.csv")
    assert first.path != second.path and first.path.exists() and second.path.exists()
    assert store.active().path == second.path


def test_failed_pointer_write_removes_the_orphan_and_keeps_previous_selection(store, monkeypatch):
    previous = store.save_upload(OTHER, "keep.csv")
    real = dataset_store.write_bytes_atomic
    calls = []

    def fail_manifest(path, data):
        calls.append(path)
        if path == store.manifest_path:
            raise OSError("disk full")
        return real(path, data)

    monkeypatch.setattr(dataset_store, "write_bytes_atomic", fail_manifest)
    with pytest.raises(OSError):
        store.save_upload(DATA + b"\n", "new.csv")
    monkeypatch.undo()

    assert [p.name for p in store.upload_dir.iterdir()] == [previous.path.name]
    assert store.active().path == previous.path


@pytest.mark.parametrize("pointer", [
    "{not json",
    "[]",
    '"text"',
    "null",
    json.dumps({"schema": 99, "active": {"kind": "upload"}}),
    json.dumps({"schema": 1, "active": "nope"}),
    json.dumps({"schema": 1, "active": {"kind": "official"}}),
    json.dumps({"schema": 1, "active": {"kind": "upload", "file": "../road_accidents.csv", "sha256": "0" * 64}}),
    json.dumps({"schema": 1, "active": {"kind": "upload", "file": "/etc/passwd", "sha256": "0" * 64}}),
    json.dumps({"schema": 1, "active": {"kind": "upload", "file": "road_accidents.csv", "sha256": "0" * 64}}),
    json.dumps({"schema": 1, "active": {"kind": "upload", "file": "upload_" + "a" * 32 + ".csv", "sha256": "bad"}}),
    json.dumps({"schema": 1, "active": {"kind": "upload", "file": "upload_" + "a" * 32 + ".csv", "sha256": "0" * 64}}),
])
def test_invalid_pointer_falls_back_to_official_with_a_warning(store, pointer):
    store.manifest_path.write_text(pointer, encoding="utf-8")
    active = store.active()
    assert active.kind == "official" and active.path == store.official_path
    assert active.warning and "official dataset is being used" in active.warning


def test_upload_modified_after_activation_is_not_trusted(store):
    active = store.save_upload(OTHER, "a.csv")
    active.path.write_bytes(OTHER + b"extra,row\n")
    fallback = store.active()
    assert fallback.kind == "official" and "checksum" in fallback.warning


def test_deleted_upload_falls_back(store):
    active = store.save_upload(OTHER, "a.csv")
    active.path.unlink()
    assert store.active().kind == "official" and "missing" in store.active().warning


def test_pointer_cannot_use_a_symlink_to_a_file_outside_uploads(store, tmp_path):
    outside = tmp_path / "outside.csv"
    outside.write_bytes(OTHER)
    store.upload_dir.mkdir()
    name = "upload_" + "b" * 32 + ".csv"
    try:
        os.symlink(outside, store.upload_dir / name)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform/account")
    store.manifest_path.write_text(json.dumps({
        "schema": 1, "active": {"kind": "upload", "file": name, "sha256": sha256_file(outside)},
    }), encoding="utf-8")
    assert store.active().kind == "official"


def test_deleting_the_pointer_returns_to_the_official_dataset(store):
    store.save_upload(OTHER, "a.csv")
    assert store.active().kind == "upload"
    store.manifest_path.unlink()
    assert store.active().kind == "official"


def test_official_missing_but_valid_upload_still_works(store):
    store.save_upload(OTHER, "a.csv")
    store.official_path.unlink()
    assert store.active().kind == "upload"


def test_corrupt_pointer_with_no_official_dataset_gives_none(store):
    store.official_path.unlink()
    store.manifest_path.write_text("{broken", encoding="utf-8")
    assert store.active() is None


def test_api_surfaces_the_fallback_warning(tmp_path, monkeypatch):
    import app as app_module
    data = tmp_path / "road_accidents.csv"
    data.write_bytes(DATA)
    monkeypatch.setattr(app_module, "DATASET_PATH", data)
    (tmp_path / "active_dataset.json").write_text("{broken", encoding="utf-8")
    body = app_module.app.test_client().get("/api/dataset/summary").get_json()
    assert body["active_dataset"]["kind"] == "official"
    assert "official dataset is being used" in body["active_dataset"]["warning"]
