import pandas as pd

from services.data_service import (
    analytics_summary,
    dataset_summary,
    dataset_preview,
    standardized_weekday_codes,
    validate_dataset,
    weekday_quality_audit,
)
from tests.helpers import synthetic_accidents


def test_dataset_schema_and_summary():
    df = synthetic_accidents(4)
    assert validate_dataset(df) == []
    summary = dataset_summary(df)
    assert summary["loaded"] is True
    assert summary["rows"] == 16
    assert summary["severity_classes"] == 4
    assert summary["has_coordinates"] is False
    assert summary["map_ready"] is False
    assert summary["weekday_audit"]["mismatched_rows"] == 0


def test_missing_required_columns_are_reported():
    df = synthetic_accidents(2).drop(columns=["Date", "Accident_Severity_C", "Weather_Conditions_H"])
    missing = validate_dataset(df)
    assert "Date" in missing
    assert "Accident_Severity_C" in missing
    assert "Weather_Conditions_H" in missing


def test_exact_duplicates_are_reported_and_collapsed_for_analysis():
    df = synthetic_accidents(2)
    duplicated = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    summary = dataset_summary(duplicated)
    assert summary["rows"] == 10
    assert summary["analysis_rows"] == 8
    assert summary["duplicate_rows"] == 2
    assert summary["duplicate_percent"] == 20.0
    assert sum(item["count"] for item in summary["severity_distribution"]) == 8
    assert sum(item["count"] for item in summary["raw_severity_distribution"]) == 10

    preview = dataset_preview(duplicated, limit=20)
    assert preview["total_rows"] == 10
    assert preview["analysis_rows"] == 8
    assert len(preview["rows"]) == 8

    analytics = analytics_summary(duplicated)
    assert sum(item["count"] for item in analytics["severity"]) == 8


def test_dataset_summary_reports_missing_values_by_column():
    df = synthetic_accidents(4)
    summary = dataset_summary(df)

    missing = {item["column"]: item for item in summary["missing_columns"]}
    vehicle_two = missing["Vehicle_Type_Involved_J_V2"]

    assert summary["missing_cell_count"] == 12
    assert vehicle_two["missing"] == 12
    assert vehicle_two["percent"] == 75.0


def test_analytics_summary_includes_weekday_distribution():
    df = synthetic_accidents(4)
    summary = analytics_summary(df)

    weekdays = {item["label"]: item["count"] for item in summary["weekdays"]}

    assert sum(weekdays.values()) == 16
    assert weekdays["Wednesday"] == 4
    assert weekdays["Saturday"] == 4

def test_weekday_codes_are_standardized_from_date_across_source_conventions():
    source = pd.DataFrame({
        "Date": ["1/9/2013", "1/1/2023", "7/1/2023"],
        "Day_of_Week": [7, 1, 7],
    })

    assert standardized_weekday_codes(source).tolist() == ["7", "7", "6"]

    audit = weekday_quality_audit(source)
    assert audit["valid_date_rows"] == 3
    assert audit["mismatched_rows"] == 2
    assert "Monday = 1" in audit["standardized_convention"]

