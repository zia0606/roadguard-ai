"""Inspect the RoadGuard AI accident dataset and save a JSON quality report."""
from __future__ import annotations

import json
from pathlib import Path

from services.data_service import (
    SEVERITY_LABELS,
    dataset_summary,
    hotspot_readiness,
    read_csv_safely,
    validate_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "road_accidents.csv"
REPORT_PATH = BASE_DIR / "reports" / "dataset_inspection.json"


def main() -> None:
    print("=" * 72)
    print("ROADGUARD AI — DATASET INSPECTION")
    print("=" * 72)
    print(f"Expected CSV: {DATASET_PATH}")
    if not DATASET_PATH.exists():
        raise SystemExit("Dataset not found. Run py download_dataset.py or place road_accidents.csv in data/.")

    df = read_csv_safely(DATASET_PATH)
    summary = dataset_summary(df)
    missing_required = validate_dataset(df)
    report = {
        "source_file": DATASET_PATH.name,
        "rows": summary["rows"],
        "analysis_rows": summary["analysis_rows"],
        "duplicate_rows": summary["duplicate_rows"],
        "duplicate_percent": summary["duplicate_percent"],
        "column_count": summary["column_count"],
        "missing_cell_count": summary["missing_cell_count"],
        "missing_columns": summary["missing_columns"],
        "schema": summary["columns"],
        "severity_distribution": summary["severity_distribution"],
        "raw_severity_distribution": summary["raw_severity_distribution"],
        "missing_required_columns": missing_required,
        "weekday_audit": summary["weekday_audit"],
        "hotspot_readiness": hotspot_readiness(df),
        "severity_codebook": {str(k): v for k, v in SEVERITY_LABELS.items()},
    }

    print(f"Raw rows in CSV: {summary['rows']:,}")
    print(f"Unique rows used for analysis: {summary['analysis_rows']:,}")
    print(f"Exact duplicate occurrences: {summary['duplicate_rows']:,} ({summary['duplicate_percent']:.2f}%)")
    print(f"Columns: {summary['column_count']}")
    print(f"Missing cells: {summary['missing_cell_count']:,}")
    print("\nColumns and data types:")
    for column in summary["columns"]:
        print(f"  {column['name']:<48} {column['dtype']:<14} unique={column['unique']}")
    print("\nSeverity distribution (unique analysis rows):")
    for item in summary["severity_distribution"]:
        print(f"  {item['code']} — {item['label']:<20} {item['count']:,}")
    print("\nRequired model columns:")
    if missing_required:
        print("  Missing: " + ", ".join(missing_required))
    else:
        print("  All required columns are present.")
    print("\nWeekday consistency:")
    weekday_audit = report["weekday_audit"]
    if weekday_audit["available"]:
        print(f"  Source codes differing from calendar dates: {weekday_audit['mismatched_rows']:,}")
        print(f"  Standardized feature convention: {weekday_audit['standardized_convention']}")
    else:
        print("  " + weekday_audit["message"])

    print("\nHotspot readiness:")
    print("  " + report["hotspot_readiness"]["message"])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nJSON report saved to: {REPORT_PATH}")
    print("Review docs/DATA_DICTIONARY.md before selecting or interpreting model features.")


if __name__ == "__main__":
    main()
