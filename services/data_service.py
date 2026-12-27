"""CSV loading, validation and descriptive summaries for RoadGuard AI."""
from __future__ import annotations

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


def read_csv_safely(path: str | Path) -> pd.DataFrame:
    """Read a CSV with common encodings; raise a useful error on failure."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode CSV file: {last_error}")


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
    has_coordinates = any(str(c).lower() in {"latitude", "lat", "longitude", "lon", "lng"} for c in df.columns)
    has_segment_id = any(token in str(c).lower() for c in df.columns for token in ("highway_id", "road_segment", "corridor_id", "route_id"))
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
        "has_highway_segment_id": has_segment_id,
        "map_ready": bool(has_coordinates),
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
    coordinate_columns = [c for c in df.columns if str(c).lower() in {"latitude", "lat", "longitude", "lon", "lng"}]
    segment_columns = [c for c in df.columns if any(token in str(c).lower() for token in ("highway_id", "road_segment", "corridor_id", "route_id"))]
    if len(coordinate_columns) >= 2:
        return {"available": True, "mode": "coordinates", "message": "Coordinate fields are present. Validate their accuracy before mapping.", "columns": coordinate_columns}
    if segment_columns:
        return {"available": False, "mode": "segment_only", "message": "A road-segment identifier is present, but latitude/longitude coordinates are not.", "columns": segment_columns}
    return {
        "available": False,
        "mode": "not_available",
        "message": "The selected CSV has chainage values but no latitude/longitude and no highway-segment identifier. Chainage values from different highway stretches must not be combined into a single geographic hotspot map.",
        "columns": [],
    }
