from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Iterable

import pandas as pd
import fitdecode


SCALAR_TYPES = (str, int, float, bool, datetime, date, time, type(None))


def _safe_value(value):
    """Keep CSV-friendly scalar values; stringify unusual FIT field values."""
    if isinstance(value, SCALAR_TYPES):
        return value
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return str(value)


def _record_to_dict(frame: fitdecode.FitDataMessage) -> dict:
    row = {}
    for field in frame.fields:
        name = getattr(field, "name", None)
        if not name:
            continue
        value = getattr(field, "value", None)
        row[name] = _safe_value(value)
    return row


def parse_fit_path(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Decode FIT record messages into a DataFrame and return detected fields."""
    records: list[dict] = []
    detected_fields: set[str] = set()

    with fitdecode.FitReader(str(path)) as fit_file:
        for frame in fit_file:
            if not isinstance(frame, fitdecode.FitDataMessage):
                continue
            if frame.name != "record":
                continue
            row = _record_to_dict(frame)
            if row:
                detected_fields.update(row.keys())
                records.append(row)

    if not records:
        raise ValueError("No FIT 'record' messages were found in this file.")

    df = pd.DataFrame.from_records(records)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    return df, sorted(detected_fields)


def parse_fit_upload(uploaded_file: BinaryIO) -> tuple[pd.DataFrame, list[str]]:
    """Decode a Streamlit UploadedFile without requiring a permanent file."""
    suffix = ".fit"
    with NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp.flush()
        return parse_fit_path(tmp.name)
