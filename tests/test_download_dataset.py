"""Strict downloader behaviour, tested with mocked sources (no internet)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import download_dataset as dd

GOOD = b"Date,Value\n" + b"2020-01-01,1\n" * 200
GOOD_MD5 = hashlib.md5(GOOD).hexdigest()
OTHER = b"Date,Value\n" + b"2021-02-02,2\n" * 200
URLS = ["https://primary.example/data.csv", "https://fallback.example/data.csv"]


def fake_downloader(contents: dict):
    """Return a downloader that writes contents[url] or raises if it is an Exception."""
    calls = []

    def _download(url: str, destination: Path) -> None:
        calls.append(url)
        item = contents[url]
        if isinstance(item, Exception):
            destination.write_bytes(b"partial")  # simulate a half-written file
            raise item
        destination.write_bytes(item)

    _download.calls = calls
    return _download


def run(tmp_path, contents, **kwargs):
    output = tmp_path / "road_accidents.csv"
    messages: list[str] = []
    result = dd.fetch_verified(
        output=output,
        sources=URLS,
        expected_md5=GOOD_MD5,
        downloader=fake_downloader(contents),
        log=messages.append,
        **kwargs,
    )
    return output, result


def leftovers(directory: Path, output: Path):
    return [p.name for p in directory.iterdir() if p != output]


def test_correct_checksum_is_saved(tmp_path):
    output, md5 = run(tmp_path, {URLS[0]: GOOD, URLS[1]: OTHER})
    assert md5 == GOOD_MD5
    assert output.read_bytes() == GOOD
    assert leftovers(tmp_path, output) == []


def test_checksum_mismatch_is_rejected_and_not_saved(tmp_path):
    output = tmp_path / "road_accidents.csv"
    with pytest.raises(dd.DatasetDownloadError) as caught:
        dd.fetch_verified(
            output=output, sources=URLS[:1], expected_md5=GOOD_MD5,
            downloader=fake_downloader({URLS[0]: OTHER}), log=lambda _m: None,
        )
    assert "checksum mismatch" in str(caught.value)
    assert not output.exists()
    assert leftovers(tmp_path, output) == []


def test_primary_failure_then_valid_fallback(tmp_path):
    output, md5 = run(tmp_path, {URLS[0]: OSError("connection refused"), URLS[1]: GOOD})
    assert md5 == GOOD_MD5
    assert output.read_bytes() == GOOD
    assert leftovers(tmp_path, output) == []


def test_wrong_checksum_on_primary_falls_through_to_valid_fallback(tmp_path):
    output, _ = run(tmp_path, {URLS[0]: OTHER, URLS[1]: GOOD})
    assert output.read_bytes() == GOOD


def test_all_sources_failing_raises_and_writes_nothing(tmp_path):
    output = tmp_path / "road_accidents.csv"
    with pytest.raises(dd.DatasetDownloadError):
        run(tmp_path, {URLS[0]: OSError("timeout"), URLS[1]: OTHER})
    assert not output.exists()
    assert leftovers(tmp_path, output) == []


def test_existing_verified_file_is_preserved_after_every_failure_mode(tmp_path):
    output = tmp_path / "road_accidents.csv"
    output.write_bytes(GOOD)
    before = hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(dd.DatasetDownloadError):
        run(tmp_path, {URLS[0]: OTHER, URLS[1]: OSError("no network")})
    assert hashlib.sha256(output.read_bytes()).hexdigest() == before
    assert leftovers(tmp_path, output) == []


def test_unexpectedly_small_file_is_rejected(tmp_path):
    tiny = b"x"
    output = tmp_path / "road_accidents.csv"
    with pytest.raises(dd.DatasetDownloadError) as caught:
        dd.fetch_verified(
            output=output, sources=URLS[:1], expected_md5=hashlib.md5(tiny).hexdigest(),
            downloader=fake_downloader({URLS[0]: tiny}), log=lambda _m: None,
        )
    assert "small" in str(caught.value)
    assert not output.exists()


def test_main_exits_with_error_and_does_not_report_success(monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise dd.DatasetDownloadError("nothing verified")

    monkeypatch.setattr(dd, "fetch_verified", boom)
    with pytest.raises(SystemExit) as caught:
        dd.main()
    assert "nothing verified" in str(caught.value)
    assert "Next: run" not in capsys.readouterr().out


def test_configured_checksum_is_the_documented_one():
    assert dd.EXPECTED_MD5 == "d56fc2265d1a5819ab7638cc50613592"
