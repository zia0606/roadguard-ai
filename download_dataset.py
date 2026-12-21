"""Download the documented Indian highway accident CSV into data/."""
from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT = DATA_DIR / "road_accidents.csv"
EXPECTED_MD5 = "d56fc2265d1a5819ab7638cc50613592"
SOURCES = [
    "https://zenodo.org/records/16946653/files/ETP_4_New_Data_Accidents.csv?download=1",
    "https://raw.githubusercontent.com/humera-k/RoadAccidentSeverityPrediction_IndianHighways/main/ETP_4_New_Data_Accidents.csv",
]


def download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "RoadGuardAI-Academic-Project/1.0"})
    with urlopen(request, timeout=45) as response, destination.open("wb") as output:
        output.write(response.read())


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".csv.part")
    last_error: Exception | None = None
    for url in SOURCES:
        try:
            print(f"Trying dataset source: {url.split('/')[2]}")
            download(url, temporary)
            if temporary.stat().st_size < 1000:
                raise ValueError("Downloaded file is unexpectedly small.")
            md5 = hashlib.md5(temporary.read_bytes()).hexdigest()
            if md5 != EXPECTED_MD5:
                print("Note: file checksum differs from the Zenodo record; continuing to schema validation.")
            temporary.replace(OUTPUT)
            print(f"Dataset saved to: {OUTPUT}")
            print(f"File size: {OUTPUT.stat().st_size:,} bytes")
            print(f"MD5: {md5}")
            print("Next: run py inspect_dataset.py to inspect its structure.")
            return
        except Exception as exc:  # pragma: no cover - depends on network availability
            last_error = exc
            print(f"Download failed: {exc}")
            temporary.unlink(missing_ok=True)
    raise SystemExit(f"Could not download the dataset. Download it manually from https://zenodo.org/records/16946653 and save as {OUTPUT}. Last error: {last_error}")


if __name__ == "__main__":
    main()
