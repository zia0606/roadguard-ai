"""Input validation for prediction requests and uploaded datasets.

Both validators read the same codebook table (data_service.CATEGORICAL_FIELDS),
so a code that is valid in an upload is valid in a prediction and vice versa.

Missing-value policy for uploads
--------------------------------
* The severity column must be complete and valid: it is the target.
* Other required model columns may contain blanks (the source itself does not,
  but real exports might). Blanks are reported as warnings and imputed later
  using statistics from the training split only. Non-blank values must still
  belong to the documented codebook.
* Vehicle_Type_Involved_J_V2 is optional and mostly empty in the source; only
  its non-blank values are checked.
* Nothing is repaired, dropped or rewritten here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from services.data_service import (
    CATEGORICAL_FIELDS,
    CHAINAGE_COLUMN,
    SECOND_VEHICLE_COLUMN,
    SEVERITY_LABELS,
    TARGET_COLUMN,
    TIME_COLUMN,
    VEHICLE_LABELS,
    validate_dataset,
)

PREDICTION_FIELDS = (
    "day_of_week", "time_of_accident", "location_type", "chainage_km",
    "roadside", "road_feature", "road_condition", "weather", "vehicle_type",
)
# ASCII digits only ([0-9], never \d, which also matches other scripts) and whole-string matches.
_PREDICTION_TIME = re.compile(r"([01][0-9]|2[0-3]):[0-5][0-9]")
_UPLOAD_TIME = re.compile(r"\s*([01]?[0-9]|2[0-3]):[0-5][0-9](:[0-5][0-9])?\s*")
_DIGITS = re.compile(r"[0-9]{1,6}")
MAX_EXAMPLES = 5


class PredictionInputError(ValueError):
    """The prediction payload is malformed or out of domain (HTTP 400)."""

    def __init__(self, errors: list[dict[str, Any]]):
        self.errors = errors
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))


class UnsupportedCategoryError(ValueError):
    """A valid code that the trained model never saw (HTTP 422)."""

    def __init__(self, errors: list[dict[str, Any]]):
        self.errors = errors
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))


# --------------------------------------------------------------------------- prediction


def _allowed_text(labels: dict[int, str]) -> str:
    return ", ".join(f"{code} ({label})" for code, label in labels.items())


def _code_value(value: Any) -> int | None:
    """Accept an int or a string of digits. Reject bool, float, None, etc."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _DIGITS.fullmatch(value.strip()):
        return int(value.strip())
    return None


def validate_prediction_payload(payload: Any) -> dict[str, Any]:
    """Return a cleaned payload or raise PredictionInputError listing every problem."""
    if not isinstance(payload, dict):
        raise PredictionInputError([{
            "field": "body",
            "code": "invalid_body",
            "message": "The request body must be a JSON object.",
        }])

    errors: list[dict[str, Any]] = []
    for name in payload:
        if name not in PREDICTION_FIELDS:
            errors.append({"field": str(name)[:60], "code": "unexpected_field", "message": "This field is not accepted."})

    cleaned: dict[str, Any] = {}
    for name in PREDICTION_FIELDS:
        if name not in payload or payload[name] is None or (isinstance(payload[name], str) and not payload[name].strip()):
            errors.append({"field": name, "code": "missing", "message": "This field is required."})
            continue
        value = payload[name]

        if name in CATEGORICAL_FIELDS:
            labels = CATEGORICAL_FIELDS[name][1]
            code = _code_value(value)
            if code is None or code not in labels:
                errors.append({
                    "field": name,
                    "code": "invalid_code",
                    "message": f"Must be one of the documented codes: {_allowed_text(labels)}.",
                })
            else:
                cleaned[name] = code
        elif name == "time_of_accident":
            if not isinstance(value, str) or not _PREDICTION_TIME.fullmatch(value):
                errors.append({"field": name, "code": "invalid_time", "message": "Must be a valid 24-hour time in HH:MM format, for example 18:30."})
            else:
                cleaned[name] = value
        else:  # chainage_km
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append({"field": name, "code": "invalid_number", "message": "Must be a number (kilometres)."})
            elif not math.isfinite(value) or value < 0:
                errors.append({"field": name, "code": "invalid_chainage", "message": "Must be a finite number that is zero or greater."})
            else:
                cleaned[name] = float(value)

    if errors:
        raise PredictionInputError(errors)
    return cleaned


def check_supported_categories(cleaned: dict[str, Any], supported: dict[str, set[str]]) -> None:
    """Reject documented codes that the trained model has no examples of."""
    problems = []
    for name, (_column, labels) in CATEGORICAL_FIELDS.items():
        known = supported.get(name)
        if known is not None and str(cleaned[name]) not in known:
            problems.append({
                "field": name,
                "code": "unsupported_category",
                "message": (
                    f"Code {cleaned[name]} ({labels[cleaned[name]]}) is documented but does not occur in the "
                    "data this model was trained on, so the model cannot estimate it."
                ),
            })
    if problems:
        raise UnsupportedCategoryError(problems)


# --------------------------------------------------------------------------- uploads


@dataclass
class UploadValidation:
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _examples(values: pd.Series) -> list[str]:
    return [str(v)[:40] for v in values.drop_duplicates().head(MAX_EXAMPLES).tolist()]


def _code_issues(series: pd.Series, allowed: dict[int, str], column: str, *, required: bool) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []
    numeric = pd.to_numeric(series, errors="coerce")
    missing = series.isna()
    non_numeric = ~missing & numeric.isna()
    out_of_book = numeric.notna() & ~numeric.isin(list(allowed))
    allowed_text = ", ".join(str(code) for code in allowed)

    if missing.any():
        item = {"column": column, "code": "missing_values", "count": int(missing.sum())}
        if required:
            item["message"] = "Blank values are not allowed in this column."
            errors.append(item)
        else:
            item["message"] = "Blank values found; they will be imputed from training data only when a model is trained."
            warnings.append(item)
    if non_numeric.any():
        errors.append({"column": column, "code": "non_numeric", "count": int(non_numeric.sum()),
                       "examples": _examples(series[non_numeric]),
                       "message": f"Values must be numeric codes ({allowed_text})."})
    if out_of_book.any():
        errors.append({"column": column, "code": "unsupported_value", "count": int(out_of_book.sum()),
                       "examples": _examples(series[out_of_book]),
                       "message": f"Values must be documented codes ({allowed_text})."})
    return errors, warnings


def validate_upload_frame(df: pd.DataFrame) -> UploadValidation:
    """Check an uploaded dataframe against the documented schema and codebooks.

    The frame is never modified. Descriptive analytics only need a valid frame;
    whether a model can be trained is a separate question (model_service).
    """
    result = UploadValidation()
    result.missing_columns = validate_dataset(df)
    if result.missing_columns:
        result.errors.append({
            "column": None, "code": "missing_columns", "count": len(result.missing_columns),
            "message": "Required columns are missing: " + ", ".join(result.missing_columns) + ".",
        })
        return result
    if len(df) == 0:
        result.errors.append({"column": None, "code": "no_rows", "count": 0,
                              "message": "The file has a header but no data rows."})
        return result

    e, w = _code_issues(df[TARGET_COLUMN], SEVERITY_LABELS, TARGET_COLUMN, required=True)
    result.errors += e
    result.warnings += w
    for _field, (column, labels) in CATEGORICAL_FIELDS.items():
        e, w = _code_issues(df[column], labels, column, required=False)
        result.errors += e
        result.warnings += w
    if SECOND_VEHICLE_COLUMN in df.columns:
        values = df[SECOND_VEHICLE_COLUMN].dropna()
        if len(values):
            e, _ = _code_issues(values, VEHICLE_LABELS, SECOND_VEHICLE_COLUMN, required=False)
            result.errors += e

    chainage = pd.to_numeric(df[CHAINAGE_COLUMN], errors="coerce")
    present = df[CHAINAGE_COLUMN].notna()
    if (~present).any():
        result.warnings.append({"column": CHAINAGE_COLUMN, "code": "missing_values", "count": int((~present).sum()),
                                "message": "Blank values found; they will be imputed from training data only when a model is trained."})
    bad_number = present & chainage.isna()
    bad_range = chainage.notna() & (np.isinf(chainage) | (chainage < 0))
    if bad_number.any():
        result.errors.append({"column": CHAINAGE_COLUMN, "code": "non_numeric", "count": int(bad_number.sum()),
                              "examples": _examples(df.loc[bad_number, CHAINAGE_COLUMN]),
                              "message": "Chainage must be numeric kilometres."})
    if bad_range.any():
        result.errors.append({"column": CHAINAGE_COLUMN, "code": "invalid_chainage", "count": int(bad_range.sum()),
                              "examples": _examples(df.loc[bad_range, CHAINAGE_COLUMN]),
                              "message": "Chainage must be finite and zero or greater."})

    times = df[TIME_COLUMN]
    time_text = times.astype("string")
    time_present = times.notna()
    bad_time = time_present & ~time_text.fillna("").str.fullmatch(_UPLOAD_TIME)
    if (~time_present).any():
        result.warnings.append({"column": TIME_COLUMN, "code": "missing_values", "count": int((~time_present).sum()),
                                "message": "Blank values found; hour and minute will be imputed from training data only when a model is trained."})
    if bad_time.any():
        result.errors.append({"column": TIME_COLUMN, "code": "invalid_time", "count": int(bad_time.sum()),
                              "examples": _examples(times[bad_time]),
                              "message": "Times must look like H:MM or HH:MM on a 24-hour clock."})

    dates = df["Date"]
    unparsed = dates.notna() & pd.to_datetime(dates, dayfirst=True, errors="coerce").isna()
    if unparsed.any():
        result.warnings.append({"column": "Date", "code": "unparseable_dates", "count": int(unparsed.sum()),
                                "examples": _examples(dates[unparsed]),
                                "message": "Dates are read as day/month/year. Rows with unreadable dates keep their recorded weekday code."})
    return result
