import pandas as pd

from services.data_service import (
    analytics_summary,
    dataset_summary,
    dataset_preview,
    standardized_weekday_codes,
    validate_dataset,
    weekday_quality_audit,
    hotspot_map_payload,
    hotspot_readiness,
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



def test_reference_dataset_map_shows_study_areas_not_accident_points():
    payload = hotspot_map_payload(synthetic_accidents(1), reference_dataset=True)

    assert payload["available"] is True
    assert payload["mode"] == "study_area_coverage"
    assert len(payload["coverage_areas"]) == 4
    assert payload["summary"]["source_study_area_records"] == 8116
    assert payload["summary"]["mappable_incident_rows"] == 0
    assert sum(area["source_records"] for area in payload["coverage_areas"]) == 8116
    assert all(area["anchors"] for area in payload["coverage_areas"])
    assert "No accident-level location" in payload["scope_note"]


def test_coordinate_map_clusters_valid_rows_and_reports_invalid_coordinates():
    df = synthetic_accidents(3)
    df["Latitude"] = 18.5000
    df["Longitude"] = 73.8000
    df.loc[0, "Latitude"] = 95.0

    payload = hotspot_map_payload(df, filters={"severity": "1"})

    assert payload["mode"] == "incident_coordinates"
    assert payload["filters_applied"] == {"severity": 1}
    assert payload["summary"]["filtered_records"] == 3
    assert payload["summary"]["mappable_incident_rows"] == 2
    assert payload["summary"]["invalid_coordinate_rows"] == 1
    assert len(payload["feature_collection"]["features"]) == 1
    feature = payload["feature_collection"]["features"][0]
    assert feature["properties"]["count"] == 2
    assert feature["properties"]["severity_breakdown"][0]["label"] == "Fatal"


def test_unverified_dataset_without_coordinates_does_not_get_reference_markers():
    payload = hotspot_map_payload(synthetic_accidents(2), reference_dataset=False)

    assert payload["available"] is False
    assert payload["mode"] == "not_available"
    assert payload["coverage_areas"] == []
    assert payload["summary"]["mappable_incident_rows"] == 0


def test_map_filter_values_are_validated():
    import pytest

    df = synthetic_accidents(2)
    df["Latitude"] = 18.5
    df["Longitude"] = 73.8
    with pytest.raises(ValueError, match="Unsupported severity"):
        hotspot_map_payload(
            df,
            filters={"severity": "99"},
        )


def test_map_readiness_requires_both_latitude_and_longitude_columns():
    df = synthetic_accidents(1)
    df["Latitude"] = 18.5

    summary = dataset_summary(df)
    readiness = hotspot_readiness(df)

    assert summary["has_coordinates"] is False
    assert summary["map_ready"] is False
    assert readiness["available"] is False

    df["Longitude"] = 73.8
    summary_with_pair = dataset_summary(df)
    readiness_with_pair = hotspot_readiness(df)

    assert summary_with_pair["has_coordinates"] is True
    assert summary_with_pair["map_ready"] is True
    assert readiness_with_pair["available"] is True
    assert readiness_with_pair["columns"] == ["Latitude", "Longitude"]
    assert summary_with_pair["valid_coordinate_rows"] == len(df)

    df["Latitude"] = 95.0
    df["Longitude"] = 200.0
    invalid_summary = dataset_summary(df)
    invalid_readiness = hotspot_readiness(df)
    assert invalid_summary["has_coordinates"] is True
    assert invalid_summary["valid_coordinate_rows"] == 0
    assert invalid_summary["map_ready"] is False
    assert invalid_readiness["available"] is False
    assert invalid_readiness["mode"] == "invalid_coordinates"
