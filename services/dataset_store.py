"""Where datasets live and which one is active.

Layout (all inside the directory that holds the official CSV, normally data/):

    road_accidents.csv        official verified source; NEVER written by uploads
    uploads/upload_<32 hex>.csv   user uploads, server-generated names only
    active_dataset.json       pointer to the active upload (absent = official)

The pointer is server-controlled, written atomically, and re-validated on every
read: the file name must match the generated pattern, resolve inside uploads/,
not be a symlink, exist, and match the SHA-256 recorded at upload time. If any
check fails the store falls back to the official dataset and reports why. To go
back to the official dataset deliberately, delete active_dataset.json.

Deduplication is NOT done here. Stored uploads keep every raw row.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from services import data_service

log = logging.getLogger(__name__)

MANIFEST_NAME = "active_dataset.json"
UPLOAD_DIRNAME = "uploads"
MANIFEST_SCHEMA = 1
UPLOAD_NAME_RE = re.compile(r"^upload_[0-9a-f]{32}\.csv$")
_SAVE_LOCK = threading.Lock()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)  # identity check against the published checksum
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=16)
def _cached_sha256(path_text: str, mtime_ns: int, size: int, inode: int) -> str:
    return sha256_file(Path(path_text))


def sha256_file_cached(path: Path) -> str:
    """SHA-256 keyed on file identity; used for the large model artifact only."""
    stat = Path(path).stat()
    return _cached_sha256(str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write *data* to *path* via a same-directory temp file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class ActiveDataset:
    path: Path
    kind: str  # "official" | "upload"
    sha256: str
    label: str
    source_verified: bool  # content matches the published source checksum
    original_name: str | None = None
    uploaded_at: str | None = None
    warning: str | None = None

    def public(self) -> dict[str, Any]:
        """Safe to return from the API: no filesystem paths."""
        return {
            "kind": self.kind,
            "label": self.label,
            "sha256": self.sha256,
            "source_verified": self.source_verified,
            "original_name": self.original_name,
            "uploaded_at": self.uploaded_at,
            "warning": self.warning,
        }


def _safe_display_name(name: str | None) -> str:
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", os.path.basename(str(name or "")))[:80].strip()
    return base or "uploaded.csv"


class DatasetStore:
    def __init__(self, official_path: Path | str):
        self.official_path = Path(official_path)

    @property
    def upload_dir(self) -> Path:
        return self.official_path.parent / UPLOAD_DIRNAME

    @property
    def manifest_path(self) -> Path:
        return self.official_path.parent / MANIFEST_NAME

    # ------------------------------------------------------------------ reading

    def _official(self) -> ActiveDataset | None:
        path = self.official_path
        if not path.is_file():
            return None
        return ActiveDataset(
            path=path,
            kind="official",
            sha256=sha256_file(path),
            label=path.name,
            source_verified=md5_file(path) == data_service.SOURCE_DATASET_MD5,
        )

    def _read_manifest(self) -> tuple[dict[str, Any] | None, str | None]:
        if not self.manifest_path.exists():
            return None, None
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, "The active-dataset pointer is unreadable."
        if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
            return None, "The active-dataset pointer is not in a supported format."
        active = manifest.get("active")
        if not isinstance(active, dict) or active.get("kind") != "upload":
            return None, "The active-dataset pointer is not in a supported format."
        return active, None

    def _resolve_upload(self, active: dict[str, Any]) -> tuple[ActiveDataset | None, str | None]:
        name = active.get("file")
        recorded = active.get("sha256")
        if not isinstance(name, str) or not UPLOAD_NAME_RE.match(name):
            return None, "The active-dataset pointer names an invalid file."
        if not isinstance(recorded, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded):
            return None, "The active-dataset pointer has no valid checksum."
        path = self.upload_dir / name
        try:
            if path.is_symlink() or not path.is_file():
                return None, "The active uploaded dataset file is missing."
            if path.resolve().parent != self.upload_dir.resolve():
                return None, "The active-dataset pointer points outside the uploads folder."
            actual = sha256_file(path)
            md5 = md5_file(path)
        except OSError:
            return None, "The active uploaded dataset could not be read."
        if actual != recorded:
            return None, "The active uploaded dataset no longer matches its recorded checksum."
        return ActiveDataset(
            path=path,
            kind="upload",
            sha256=actual,
            label=_safe_display_name(active.get("original_name")),
            source_verified=md5 == data_service.SOURCE_DATASET_MD5,
            original_name=_safe_display_name(active.get("original_name")),
            uploaded_at=str(active.get("uploaded_at") or "")[:40] or None,
        ), None

    def active(self) -> ActiveDataset | None:
        """The dataset every part of the app should use, or None if there is none."""
        pointer, problem = self._read_manifest()
        if pointer is not None:
            dataset, problem = self._resolve_upload(pointer)
            if dataset is not None:
                return dataset
        official = self._official()
        if problem:
            log.warning("Ignoring active-dataset pointer: %s", problem)
            if official is not None:
                official = replace(official, warning=problem + " The official dataset is being used instead.")
        return official

    # ------------------------------------------------------------------ writing

    def save_upload(self, data: bytes, original_name: str | None) -> ActiveDataset:
        """Store *data* under a generated name and make it active. Never touches the official CSV.

        The caller must have validated *data* first. The pointer is switched only
        after the file is fully on disk, so a failure leaves the old selection intact.
        """
        with _SAVE_LOCK:
            name = f"upload_{uuid.uuid4().hex}.csv"
            target = self.upload_dir / name
            write_bytes_atomic(target, data)
            try:
                sha = sha256_file(target)
                display = _safe_display_name(original_name)
                manifest = {
                    "schema": MANIFEST_SCHEMA,
                    "active": {
                        "kind": "upload",
                        "file": name,
                        "sha256": sha,
                        "bytes": len(data),
                        "original_name": display,
                        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                }
                write_bytes_atomic(self.manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
            except BaseException:
                target.unlink(missing_ok=True)
                raise
        dataset = self.active()
        if dataset is None or dataset.kind != "upload" or dataset.sha256 != sha:
            raise RuntimeError("The uploaded dataset could not be activated.")
        return dataset
