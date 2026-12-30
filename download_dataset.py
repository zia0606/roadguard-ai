"""Download the documented Indian highway accident CSV into data/.

Integrity policy
----------------
The MD5 below is the identity of the published source file (Zenodo record
16946653). It is used as a source-integrity check, not as a security control.
A downloaded file is accepted only when its MD5 matches. A mismatching file is
discarded and the next source is tried. The official CSV is replaced only after
a source has been verified, so a failed run never damages an existing file.

If the upstream dataset is ever revised on purpose, update EXPECTED_MD5 here and
the matching constants and documentation in the same change.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Callable, Sequence
from urllib.request import Request, urlopen

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT = DATA_DIR / "road_accidents.csv"
EXPECTED_MD5 = "d56fc2265d1a5819ab7638cc50613592"
MIN_BYTES = 1000
MAX_BYTES = 50 * 1024 * 1024  # the real file is about 346 KB; refuse anything absurd
SOURCES = [
    "https://zenodo.org/records/16946653/files/ETP_4_New_Data_Accidents.csv?download=1",
    "https://raw.githubusercontent.com/humera-k/RoadAccidentSeverityPrediction_IndianHighways/main/ETP_4_New_Data_Accidents.csv",
]


class DatasetDownloadError(RuntimeError):
    """Raised when no configured source produced a checksum-verified dataset."""


def download(url: str, destination: Path) -> None:
    """Stream *url* into *destination*, refusing oversized responses."""
    request = Request(url, headers={"User-Agent": "RoadGuardAI-Academic-Project/1.0"})
    written = 0
    with urlopen(request, timeout=45) as response, destination.open("wb") as output:
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > MAX_BYTES:
                raise ValueError("Downloaded file is unexpectedly large.")
            output.write(chunk)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_verified(
    output: Path = OUTPUT,
    sources: Sequence[str] = tuple(SOURCES),
    expected_md5: str = EXPECTED_MD5,
    downloader: Callable[[str, Path], None] = download,
    min_bytes: int = MIN_BYTES,
    log: Callable[[str], None] = print,
) -> str:
    """Download from the first source whose content matches *expected_md5*.

    Returns the verified MD5. Raises DatasetDownloadError if no source verifies.
    *output* is never modified unless a verified file is available, and no
    temporary file is left behind on any path.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for url in sources:
        host = url.split("/")[2] if "//" in url else url
        log(f"Trying dataset source: {host}")
        handle, name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.", suffix=".part")
        os.close(handle)
        temporary = Path(name)
        try:
            downloader(url, temporary)
            size = temporary.stat().st_size
            if size < min_bytes:
                raise ValueError(f"file is unexpectedly small ({size} bytes)")
            actual = _md5(temporary)
            if actual != expected_md5:
                raise ValueError(f"checksum mismatch (expected {expected_md5}, received {actual})")
            os.replace(temporary, output)
            log(f"Dataset saved to: {output}")
            log(f"File size: {output.stat().st_size:,} bytes")
            log(f"MD5 verified: {actual}")
            return actual
        except Exception as exc:  # network errors, bad size, bad checksum
            problems.append(f"{host}: {exc}")
            log(f"Source rejected: {exc}")
        finally:
            temporary.unlink(missing_ok=True)
    raise DatasetDownloadError(
        "No source produced a checksum-verified dataset, so nothing was written. "
        f"Download it manually from https://zenodo.org/records/16946653 and save it as {output}. "
        "Problems: " + "; ".join(problems)
    )


def main() -> None:
    try:
        fetch_verified()
    except DatasetDownloadError as exc:
        raise SystemExit(str(exc))
    print("Next: run py inspect_dataset.py to inspect its structure.")


if __name__ == "__main__":
    main()
