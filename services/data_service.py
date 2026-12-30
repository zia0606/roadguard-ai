"""CSV loading, validation and descriptive summaries for RoadGuard AI."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd

TARGET_COLUMN = "Accident_Severity_C"
REQUIRED_COLUMNS = {
    "Date",
    "Day_of_Week",
    "Time_of_Accident",
    "Accident_Location_A",
    "Accident_Location_A_Chainage_km",
    "Accident_Location_A_Chainage_km_RoadSide",
    "Accident_Severity_C",
    "Road_Feature_E",
    "Road_Condition_F",
    "Weather_Conditions_H",
    "Vehicle_Type_Involved_J_V1",
}

SEVERITY_LABELS = {
    1: "Fatal",
    2: "Grievous injury",
    3: "Minor injury",
    4: "No injury",
}
DAY_LABELS = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday",
}
LOCATION_LABELS = {1: "Urban", 2: "Rural", 3: "Unallocated"}
ROADSIDE_LABELS = {1: "Left-hand side", 2: "Right-hand side"}
ROAD_FEATURE_LABELS = {
    1: "Single lane",
    2: "Two lanes",
    3: "Three or more lanes without central divider",
    4: "Four or more lanes with central divider",
}
ROAD_CONDITION_LABELS = {
    1: "Straight road", 2: "Slight curve", 3: "Sharp curve", 4: "Flat road",
    5: "Gentle incline", 6: "Steep incline", 7: "Hump", 8: "Dip",
}
WEATHER_LABELS = {
    1: "Fine", 2: "Mist / fog", 3: "Cloud", 4: "Light rain",
    5: "Heavy rain", 6: "Hail / sleet", 7: "Snow", 8: "Strong wind",
    9: "Dust storm", 10: "Very hot", 11: "Very cold",
    12: "Other extraordinary conditions",
}
VEHICLE_LABELS = {
    1: "Car / Jeep / Van", 2: "SUV", 3: "Bus", 4: "Mini bus", 5: "Truck",
    6: "Two-wheeler", 7: "Three-wheeler", 8: "Cycle", 9: "Pedestrian",
    10: "Tractor", 11: "Unknown", 12: "Animal", 13: "Objects",
    14: "LCV", 15: "MAV",
}


CHAINAGE_COLUMN = "Accident_Location_A_Chainage_km"
TIME_COLUMN = "Time_of_Accident"

# Single source of truth for the categorical model inputs:
#   model/prediction field -> (source CSV column, documented codebook).
# Upload validation, prediction validation and build_features all read this table.
CATEGORICAL_FIELDS: dict[str, tuple[str, dict[int, str]]] = {
    "day_of_week": ("Day_of_Week", DAY_LABELS),
    "location_type": ("Accident_Location_A", LOCATION_LABELS),
    "roadside": ("Accident_Location_A_Chainage_km_RoadSide", ROADSIDE_LABELS),
    "road_feature": ("Road_Feature_E", ROAD_FEATURE_LABELS),
    "road_condition": ("Road_Condition_F", ROAD_CONDITION_LABELS),
    "weather": ("Weather_Conditions_H", WEATHER_LABELS),
    "vehicle_type": ("Vehicle_Type_Involved_J_V1", VEHICLE_LABELS),
}
# Optional source column with the same codebook; excluded from the model because it is mostly empty.
SECOND_VEHICLE_COLUMN = "Vehicle_Type_Involved_J_V2"

SOURCE_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin1")


def parse_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes with common encodings; raise ValueError on failure.

    pandas parser errors (ParserError, EmptyDataError) are ValueError subclasses.
    """
    last_error: Exception | None = None
    for encoding in SOURCE_ENCODINGS:
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode CSV file: {last_error}")


def read_csv_safely(path: str | Path) -> pd.DataFrame:
    """Read a CSV with common encodings; raise a useful error on failure."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return parse_csv_bytes(path.read_bytes())


def validate_dataset(df: pd.DataFrame) -> list[str]:
    """Return missing required columns. An empty list means usable for this project."""
    return sorted(REQUIRED_COLUMNS.difference(df.columns))



def standardized_weekday_codes(df: pd.DataFrame) -> pd.Series:
    """Return ISO weekday codes (Monday=1..Sunday=7), deriving them from Date.

    The public source CSV mixes weekday-numbering conventions across source
    periods. Date is therefore the canonical source for the model and charts.
    Original Day_of_Week values remain untouched in the source dataframe.
    """
    if "Day_of_Week" in df.columns:
        raw_codes = df["Day_of_Week"].astype("string").str.strip()
    else:
        raw_codes = pd.Series(pd.NA, index=df.index, dtype="string")

    if "Date" not in df.columns:
        return raw_codes

    parsed_dates = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    iso_codes = parsed_dates.dt.isocalendar().day.astype("string")
    return iso_codes.where(parsed_dates.notna(), raw_codes)


def weekday_quality_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compare recorded weekday codes with calendar dates without mutating data."""
    if "Date" not in df.columns or "Day_of_Week" not in df.columns:
        return {
            "available": False,
            "message": "Date and Day_of_Week are both required for the weekday consistency audit.",
        }

    parsed_dates = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    raw_codes = pd.to_numeric(df["Day_of_Week"], errors="coerce")
    expected_codes = parsed_dates.dt.isocalendar().day.astype("float64")
    comparable = parsed_dates.notna() & raw_codes.notna()
    mismatches = (raw_codes.ne(expected_codes) & comparable).fillna(False)

    valid_date_rows = int(parsed_dates.notna().sum())
    invalid_date_rows = int(parsed_dates.isna().sum())
    compared_rows = int(comparable.sum())
    mismatch_count = int(mismatches.sum())
    convention = "ISO 8601: Monday = 1, Tuesday = 2, … Sunday = 7"

    if mismatch_count:
        message = (
            f"{mismatch_count:,} recorded weekday codes differ from the calendar date. "
            "RoadGuard derives the standardized weekday from Date for analytics and model features."
        )
    else:
        message = (
            "Recorded weekday codes agree with the calendar date. "
            "RoadGuard uses ISO weekday values (Monday = 1 through Sunday = 7)."
        )

    if invalid_date_rows:
        message += f" {invalid_date_rows:,} rows have dates that could not be parsed; those rows retain their recorded weekday code."

    return {
        "available": True,
        "date_format": "day/month/year",
        "valid_date_rows": valid_date_rows,
        "invalid_date_rows": invalid_date_rows,
        "missing_source_codes": int(raw_codes.isna().sum()),
        "compared_rows": compared_rows,
        "mismatched_rows": mismatch_count,
        "standardized_convention": convention,
        "message": message,
    }


def _as_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _distribution(series: pd.Series, labels: dict[int, str] | None = None) -> list[dict[str, Any]]:
    counts = series.dropna().value_counts().sort_values(ascending=False)
    results: list[dict[str, Any]] = []
    for value, count in counts.items():
        code = _as_int(value)
        label = labels.get(code, str(value)) if labels and code is not None else str(value)
        results.append({"code": code if code is not None else str(value), "label": label, "count": int(count)})
    return results


def unique_analysis_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return an analysis view with exact repeated rows collapsed.

    The original uploaded CSV is never modified. This view is used so exact
    repeated rows do not silently overweight descriptive charts or leak from
    training data into the held-out test split. Because the source has no unique
    event ID, this is a transparent project-level data-quality assumption, not
    proof that each identical row is an erroneous duplicate.
    """
    return df.drop_duplicates(keep="first").copy()


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().sum()
    analysis_df = unique_analysis_frame(df)
    missing_columns = [
        {"column": str(column), "missing": int(count), "percent": round(float(count) / max(len(df), 1) * 100, 2)}
        for column, count in missing.items() if count > 0
    ]
    severity = _distribution(analysis_df[TARGET_COLUMN], SEVERITY_LABELS) if TARGET_COLUMN in analysis_df.columns else []
    raw_severity = _distribution(df[TARGET_COLUMN], SEVERITY_LABELS) if TARGET_COLUMN in df.columns else []
    columns = [{"name": str(column), "dtype": str(df[column].dtype), "unique": int(df[column].nunique(dropna=True))}
               for column in df.columns]
    latitude_column, longitude_column = _coordinate_column_pair(df)
    has_coordinates = bool(latitude_column and longitude_column)
    valid_coordinate_rows = 0
    if has_coordinates:
        latitude_values = pd.to_numeric(df[latitude_column], errors="coerce")
        longitude_values = pd.to_numeric(df[longitude_column], errors="coerce")
        valid_coordinate_mask = (
            latitude_values.between(-90, 90)
            & longitude_values.between(-180, 180)
        )
        valid_coordinate_rows = int(valid_coordinate_mask.sum())
    has_segment_id = any(
        token in str(column).casefold()
        for column in df.columns
        for token in ("highway_id", "road_segment", "corridor_id", "route_id")
    )
    return {
        "loaded": True,
        "rows": int(len(df)),
        "analysis_rows": int(len(analysis_df)),
        "column_count": int(len(df.columns)),
        "columns": columns,
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_percent": round(float(df.duplicated().sum()) / max(len(df), 1) * 100, 2),
        "missing_cell_count": int(missing.sum()),
        "missing_columns": missing_columns,
        "severity_distribution": severity,
        "raw_severity_distribution": raw_severity,
        "severity_classes": len(severity),
        "weekday_audit": weekday_quality_audit(df),
        "has_coordinates": has_coordinates,
        "valid_coordinate_rows": valid_coordinate_rows,
        "has_highway_segment_id": has_segment_id,
        "map_ready": valid_coordinate_rows > 0,
    }


def dataset_preview(df: pd.DataFrame, limit: int = 15) -> dict[str, Any]:
    analysis_df = unique_analysis_frame(df)
    source_view = analysis_df.head(limit)
    view = source_view.copy().astype(object).where(pd.notna(source_view), None)
    rows = []
    for record in view.to_dict(orient="records"):
        rows.append({str(k): (v.item() if hasattr(v, "item") else v) for k, v in record.items()})
    return {
        "columns": [str(c) for c in analysis_df.columns],
        "rows": rows,
        "total_rows": int(len(df)),
        "analysis_rows": int(len(analysis_df)),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def analytics_summary(df: pd.DataFrame) -> dict[str, Any]:
    raw_rows = int(len(df))
    duplicate_rows = int(df.duplicated().sum())
    df = unique_analysis_frame(df)
    severity = _distribution(df[TARGET_COLUMN], SEVERITY_LABELS) if TARGET_COLUMN in df.columns else []
    weather = _distribution(df["Weather_Conditions_H"], WEATHER_LABELS) if "Weather_Conditions_H" in df.columns else []
    weekdays = _distribution(standardized_weekday_codes(df), DAY_LABELS) if "Day_of_Week" in df.columns else []
    vehicles = _distribution(df["Vehicle_Type_Involved_J_V1"], VEHICLE_LABELS) if "Vehicle_Type_Involved_J_V1" in df.columns else []

    time_counts: dict[str, int] = {"Night": 0, "Morning": 0, "Afternoon": 0, "Evening": 0}
    if "Time_of_Accident" in df.columns:
        for value in df["Time_of_Accident"].dropna().astype(str):
            try:
                hour = int(value.split(":", 1)[0])
            except (ValueError, IndexError):
                continue
            if 5 <= hour < 12:
                bucket = "Morning"
            elif 12 <= hour < 17:
                bucket = "Afternoon"
            elif 17 <= hour < 21:
                bucket = "Evening"
            else:
                bucket = "Night"
            time_counts[bucket] += 1

    return {
        "raw_rows": raw_rows,
        "analysis_rows": int(len(df)),
        "duplicate_rows": duplicate_rows,
        "severity": severity,
        "weather": weather,
        "weekdays": weekdays,
        "vehicles": vehicles,
        "time_of_day": [{"label": k, "count": v} for k, v in time_counts.items()],
    }


def hotspot_readiness(df: pd.DataFrame) -> dict[str, Any]:
    latitude_column, longitude_column = _coordinate_column_pair(df)
    coordinate_columns = [column for column in (latitude_column, longitude_column) if column]
    segment_columns = [
        str(column) for column in df.columns
        if any(token in str(column).casefold() for token in ("highway_id", "road_segment", "corridor_id", "route_id"))
    ]
    if latitude_column and longitude_column:
        latitude_values = pd.to_numeric(df[latitude_column], errors="coerce")
        longitude_values = pd.to_numeric(df[longitude_column], errors="coerce")
        valid_rows = int((
            latitude_values.between(-90, 90)
            & longitude_values.between(-180, 180)
        ).sum())
        if valid_rows:
            return {
                "available": True,
                "mode": "coordinates",
                "message": f"A latitude/longitude pair is present with {valid_rows:,} valid coordinate rows. Validate positional accuracy before interpreting hotspots.",
                "columns": coordinate_columns,
                "valid_coordinate_rows": valid_rows,
            }
        return {
            "available": False,
            "mode": "invalid_coordinates",
            "message": "Latitude and longitude columns exist, but no valid coordinate pairs were found.",
            "columns": coordinate_columns,
            "valid_coordinate_rows": 0,
        }
    if segment_columns:
        return {"available": False, "mode": "segment_only", "message": "A road-segment identifier is present, but latitude/longitude coordinates are not.", "columns": segment_columns}
    return {
        "available": False,
        "mode": "not_available",
        "message": "The selected CSV has chainage values but no latitude/longitude and no highway-segment identifier. Chainage values from different highway stretches must not be combined into a single geographic hotspot map.",
        "columns": [],
    }


# The public Zenodo record publishes this checksum for the original CSV.
# It is used only to decide whether the study-area metadata below applies.
SOURCE_DATASET_MD5 = "d56fc2265d1a5819ab7638cc50613592"
SOURCE_DATASET_RECORDS = 8116

# The paper reports record totals for these four study areas. Coordinates are
# locality/city-centre reference anchors only: they are NOT accident coordinates
# and the dashed links in the UI are schematic, not surveyed road alignments.
STUDY_AREA_COVERAGE = [
    {
        "id": "pune-solapur",
        "name": "Pune–Solapur",
        "region": "Maharashtra, India",
        "road_reference": "NH-9 (numbering cited in the study)",
        "source_records": 2804,
        "chainage_ranges": ["144.400–249.000 km"],
        "anchors": [
            {"name": "Pune", "latitude": 18.5204, "longitude": 73.8567, "role": "City reference"},
            {"name": "Solapur", "latitude": 17.6800, "longitude": 75.9200, "role": "City reference"},
        ],
    },
    {
        "id": "barwa-adda-panagarh",
        "name": "Barwa Adda–Panagarh",
        "region": "Jharkhand and West Bengal, India",
        "road_reference": "NH-2 (numbering cited in the study)",
        "source_records": 3710,
        "chainage_ranges": ["398.240–521.120 km"],
        "anchors": [
            {"name": "Barwa Adda", "latitude": 23.85326, "longitude": 86.42086, "role": "Locality reference"},
            {"name": "Panagarh", "latitude": 23.45606, "longitude": 87.44718, "role": "Town reference"},
        ],
    },
    {
        "id": "chengapally-walayar",
        "name": "Chengapally–Walayar",
        "region": "Tamil Nadu–Kerala border region, India",
        "road_reference": "Chengapally–Walayar study stretch",
        "source_records": 422,
        "chainage_ranges": ["102.035–144.680 km", "170.880–183.010 km"],
        "anchors": [
            {"name": "Chengapally", "latitude": 11.198789, "longitude": 77.422768, "role": "Town reference"},
            {"name": "Walayar", "latitude": 10.8428, "longitude": 76.8388, "role": "Town reference"},
        ],
    },
    {
        "id": "nagpur-region",
        "name": "Nagpur region",
        "region": "Maharashtra, India",
        "road_reference": "Regional study area; highway segment not specified",
        "source_records": 1180,
        "chainage_ranges": [],
        "anchors": [
            {"name": "Nagpur", "latitude": 21.1500, "longitude": 79.0900, "role": "Regional city reference"},
        ],
    },
]


class MapFilterError(ValueError):
    """A map filter value is not valid. The message is written by this project and is safe to show."""


def _coordinate_column_pair(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Find a conventional latitude/longitude pair without guessing other fields."""
    lookup = {str(column).strip().casefold(): str(column) for column in df.columns}
    latitude = next((lookup[name] for name in ("latitude", "lat") if name in lookup), None)
    longitude = next((lookup[name] for name in ("longitude", "lon", "lng", "long") if name in lookup), None)
    return latitude, longitude


def _map_filter_frame(df: pd.DataFrame, filters: dict[str, Any] | None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply only documented categorical filters to a deduplicated analysis view."""
    filtered = unique_analysis_frame(df)
    applied: dict[str, int] = {}
    filter_specs = {
        "severity": ("Accident_Severity_C", {1, 2, 3, 4}),
        "location_type": ("Accident_Location_A", {1, 2, 3}),
        "roadside": ("Accident_Location_A_Chainage_km_RoadSide", {1, 2}),
    }

    for filter_name, (column, allowed_values) in filter_specs.items():
        raw_value = (filters or {}).get(filter_name, "")
        if raw_value in (None, ""):
            continue
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as exc:
            raise MapFilterError(f"Invalid {filter_name} filter.") from exc
        if value not in allowed_values:
            raise MapFilterError(f"Unsupported {filter_name} filter value: {value}.")
        if column not in filtered.columns:
            raise MapFilterError(f"The dataset does not contain {column}, required for this filter.")
        numeric_values = pd.to_numeric(filtered[column], errors="coerce")
        filtered = filtered.loc[numeric_values.eq(value)].copy()
        applied[filter_name] = value

    return filtered, applied


def _coordinate_features(df: pd.DataFrame, latitude_column: str, longitude_column: str) -> tuple[list[dict[str, Any]], int, int]:
    """Create approximately 100 m coordinate clusters, not one marker per row."""
    latitude = pd.to_numeric(df[latitude_column], errors="coerce")
    longitude = pd.to_numeric(df[longitude_column], errors="coerce")
    valid = latitude.between(-90, 90) & longitude.between(-180, 180)
    valid_df = df.loc[valid].copy()
    if valid_df.empty:
        return [], 0, int(len(df))

    valid_df["_map_lat"] = latitude.loc[valid].round(3)
    valid_df["_map_lon"] = longitude.loc[valid].round(3)
    features: list[dict[str, Any]] = []

    for (grid_lat, grid_lon), group in valid_df.groupby(["_map_lat", "_map_lon"], sort=False):
        severity_breakdown = (
            _distribution(group[TARGET_COLUMN], SEVERITY_LABELS)
            if TARGET_COLUMN in group.columns else []
        )
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [
                    round(float(pd.to_numeric(group[longitude_column], errors="coerce").mean()), 6),
                    round(float(pd.to_numeric(group[latitude_column], errors="coerce").mean()), 6),
                ],
            },
            "properties": {
                "count": int(len(group)),
                "grid_latitude": float(grid_lat),
                "grid_longitude": float(grid_lon),
                "severity_breakdown": severity_breakdown,
            },
        })

    return features, int(valid.sum()), int((~valid).sum())


def hotspot_map_payload(
    df: pd.DataFrame,
    *,
    reference_dataset: bool = False,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a truthful map payload from coordinates or verified source metadata.

    The original Zenodo CSV has no per-incident coordinates and no corridor key.
    Its publication does describe four study areas and their record totals; those
    can be shown as coverage references only after the raw-file checksum matches.
    """
    latitude_column, longitude_column = _coordinate_column_pair(df)
    if latitude_column and longitude_column:
        filtered, applied_filters = _map_filter_frame(df, filters)
        features, valid_rows, invalid_rows = _coordinate_features(
            filtered, latitude_column, longitude_column
        )
        raw_rows = int(len(df))
        analysis_rows = int(len(unique_analysis_frame(df)))
        map_mode = "incident_coordinates" if valid_rows else "invalid_coordinates"
        message = (
            "Markers aggregate valid accident coordinates into approximately 0.001° cells. "
            "Use the filters to inspect the mapped records."
            if valid_rows else
            "Latitude and longitude columns were found, but no valid coordinate pairs remain after validation and filtering."
        )
        return {
            "loaded": True,
            "available": bool(valid_rows),
            "mode": map_mode,
            "message": message,
            "scope_note": "Coordinate clusters are derived from the supplied CSV. Each marker represents one rounded coordinate cell, not necessarily one accident.",
            "filters_supported": True,
            "filters_applied": applied_filters,
            "coordinate_columns": {
                "latitude": latitude_column,
                "longitude": longitude_column,
            },
            "summary": {
                "raw_records": raw_rows,
                "analysis_records": analysis_rows,
                "duplicate_records": int(df.duplicated().sum()),
                "filtered_records": int(len(filtered)),
                "mappable_incident_rows": valid_rows,
                "invalid_coordinate_rows": invalid_rows,
                "map_clusters": int(len(features)),
            },
            "feature_collection": {
                "type": "FeatureCollection",
                "features": features,
            },
            "coverage_areas": [],
        }

    if reference_dataset:
        return {
            "loaded": True,
            "available": True,
            "mode": "study_area_coverage",
            "message": (
                "The verified Zenodo source identifies four study areas and their record totals, "
                "but the CSV does not identify which corridor each row belongs to. The map therefore "
                "shows study-area reference anchors only, not individual accident locations."
            ),
            "scope_note": (
                "Pins are locality/city reference anchors. Dashed connectors are schematic links, "
                "not surveyed road alignments. No accident-level location is inferred from chainage."
            ),
            "filters_supported": False,
            "summary": {
                "raw_records": int(len(df)),
                "analysis_records": int(len(unique_analysis_frame(df))),
                "duplicate_records": int(df.duplicated().sum()),
                "study_areas": int(len(STUDY_AREA_COVERAGE)),
                "source_study_area_records": int(sum(area["source_records"] for area in STUDY_AREA_COVERAGE)),
                "mappable_incident_rows": 0,
            },
            "feature_collection": {"type": "FeatureCollection", "features": []},
            "coverage_areas": STUDY_AREA_COVERAGE,
        }

    segment_columns = [
        str(column) for column in df.columns
        if any(token in str(column).casefold() for token in ("highway_id", "road_segment", "corridor_id", "route_id"))
    ]
    if segment_columns:
        return {
            "loaded": True,
            "available": False,
            "mode": "segment_only",
            "message": "A route or segment identifier is present, but the file has no coordinate pair or verified route geometry to place it on a map.",
            "scope_note": "A route identifier alone is not a latitude/longitude location.",
            "filters_supported": False,
            "summary": {
                "raw_records": int(len(df)),
                "analysis_records": int(len(unique_analysis_frame(df))),
                "duplicate_records": int(df.duplicated().sum()),
                "mappable_incident_rows": 0,
            },
            "feature_collection": {"type": "FeatureCollection", "features": []},
            "coverage_areas": [],
        }

    return {
        "loaded": True,
        "available": False,
        "mode": "not_available",
        "message": (
            "This dataset has no latitude/longitude pair and no verified study-area metadata. "
            "Chainage alone cannot locate an accident without its highway reference."
        ),
        "scope_note": "Add validated latitude/longitude fields or a documented highway-and-chainage reference to enable geographic mapping.",
        "filters_supported": False,
        "summary": {
            "raw_records": int(len(df)),
            "analysis_records": int(len(unique_analysis_frame(df))),
            "duplicate_records": int(df.duplicated().sum()),
            "mappable_incident_rows": 0,
        },
        "feature_collection": {"type": "FeatureCollection", "features": []},
        "coverage_areas": [],
    }
