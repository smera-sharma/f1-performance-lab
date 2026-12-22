
"""Transform Jolpica Bronze lap timings into the cleaned Silver layer."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from f1pipe.config import get_config

LAP_TIME_PATTERN = re.compile(r"^(\d+):([0-5]\d)\.(\d{3})$")
DEFAULT_REVIEW_THRESHOLD_SECONDS = 150.0

SILVER_LAPS_COLUMNS = [
    "season",
    "round_number",
    "event_name",
    "circuit_id",
    "lap_number",
    "driver_id",
    "lap_time_raw",
    "lap_time_seconds",
    "position",
    "session_type",
    "source",
    "ingested_at_utc",
    "timing_quality_flag",
]


class JolpicaSilverError(ValueError):
    """Raised when Bronze data cannot be safely transformed."""


def round_silver_path(
    silver_dir: Path,
    season: int,
    round_number: int,
) -> Path:
    """Build the Silver Parquet path for one season and round."""
    return (
        silver_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "laps.parquet"
    )


def _parse_lap_time(value: object) -> float:
    """Convert M:SS.sss to seconds without silently accepting bad values."""
    if pd.isna(value):
        raise JolpicaSilverError("Lap time cannot be missing.")

    raw = str(value).strip()
    match = LAP_TIME_PATTERN.fullmatch(raw)

    if match is None:
        raise JolpicaSilverError(f"Malformed lap time: {value!r}")

    minutes, seconds, milliseconds = map(int, match.groups())
    return minutes * 60 + seconds + milliseconds / 1000


def transform_bronze_laps(
    bronze_df: pd.DataFrame,
    review_threshold_seconds: float = DEFAULT_REVIEW_THRESHOLD_SECONDS,
) -> pd.DataFrame:
    """Clean Bronze lap records while preserving all valid timing values."""
    if review_threshold_seconds <= 0:
        raise JolpicaSilverError("Review threshold must be positive.")

    df = bronze_df.copy()

    # DuckDB may add this Hive partition column when reading Parquet.
    df = df.drop(columns=["round"], errors="ignore")

    required = {
        "season",
        "round_number",
        "event_name",
        "circuit_id",
        "lap_number",
        "driver_id",
        "lap_time",
        "position",
        "session_type",
        "source",
        "ingested_at_utc",
    }

    missing = required.difference(df.columns)
    if missing:
        raise JolpicaSilverError(
            f"Bronze data is missing required columns: {sorted(missing)}"
        )

    df = df[list(required)].copy()

    # Normalize text fields.
    for column in ("event_name", "circuit_id", "driver_id"):
        df[column] = df[column].astype("string").str.strip()

    df["circuit_id"] = df["circuit_id"].str.lower()
    df["driver_id"] = df["driver_id"].str.lower()

    for column in ("session_type", "source"):
        df[column] = df[column].astype("string").str.strip()

    # Convert numeric fields strictly.
    for column in ("season", "round_number", "lap_number"):
        try:
            numeric = pd.to_numeric(df[column], errors="raise")
            if numeric.isna().any() or (numeric % 1 != 0).any():
                raise ValueError("Expected whole-number values.")
            df[column] = numeric.astype("int64")
        except (TypeError, ValueError, OverflowError) as exc:
            raise JolpicaSilverError(
                f"Invalid integer values in {column}."
            ) from exc

    try:
        position = pd.to_numeric(df["position"], errors="raise")
        if position.dropna().mod(1).ne(0).any():
            raise ValueError("Expected whole-number positions.")
        df["position"] = position.astype("Int64")
    except (TypeError, ValueError, OverflowError) as exc:
        raise JolpicaSilverError("Invalid position values.") from exc

    # Preserve the original timing text and derive numeric seconds.
    df["lap_time_raw"] = df["lap_time"].astype("string")
    try:
        df["lap_time_seconds"] = df["lap_time_raw"].map(
            _parse_lap_time
        ).astype("float64")
    except JolpicaSilverError:
        raise
    except (TypeError, ValueError) as exc:
        raise JolpicaSilverError("Could not parse lap times.") from exc

    # Parse timestamps and normalize to UTC.
    try:
        df["ingested_at_utc"] = pd.to_datetime(
            df["ingested_at_utc"],
            errors="raise",
            utc=True,
        )
    except (TypeError, ValueError) as exc:
        raise JolpicaSilverError(
            "Invalid ingested_at_utc timestamp."
        ) from exc

    # Flag unusual durations for review; never discard them.
    df["timing_quality_flag"] = "ok"
    df.loc[
        df["lap_time_seconds"] > review_threshold_seconds,
        "timing_quality_flag",
    ] = "review"

    # Reject duplicate driver/lap records.
    key = ["season", "round_number", "lap_number", "driver_id"]
    if df.duplicated(subset=key).any():
        raise JolpicaSilverError(
            f"Duplicate lap records found for key: {key}"
        )

    df = df.drop(columns=["lap_time"])
    return df[SILVER_LAPS_COLUMNS].sort_values(
        ["season", "round_number", "lap_number", "driver_id"]
    ).reset_index(drop=True)


def _write_parquet_atomic(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Write a Silver Parquet file atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}_",
        suffix=".tmp.parquet",
    )
    os.close(fd)
    temporary_path = Path(temporary_name)

    try:
        df.to_parquet(temporary_path, index=False)
        if not temporary_path.is_file():
            raise JolpicaSilverError(
                "Temporary Silver Parquet file was not created."
            )
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    return output_path


def clean_round_laps(
    season: int,
    round_number: int,
    config=None,
    review_threshold_seconds: float = DEFAULT_REVIEW_THRESHOLD_SECONDS,
) -> Path:
    """Read one Bronze partition, transform it, and write its Silver output."""
    config = config or get_config()

    bronze_path = (
        config.bronze_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "laps.parquet"
    )

    if not bronze_path.is_file():
        raise JolpicaSilverError(
            f"Bronze Parquet file not found: {bronze_path}"
        )

    try:
        bronze_df = duckdb.query(
            "SELECT * FROM read_parquet(?)",
            params=[str(bronze_path)],
        ).df()
    except Exception as exc:
        raise JolpicaSilverError(
            f"Could not read Bronze Parquet: {bronze_path}"
        ) from exc

    silver_df = transform_bronze_laps(
        bronze_df,
        review_threshold_seconds=review_threshold_seconds,
    )

    output_path = round_silver_path(
        config.silver_dir,
        season,
        round_number,
    )
    return _write_parquet_atomic(silver_df, output_path)

def clean_season_laps(
    season: int,
    config=None,
    review_threshold_seconds: float = DEFAULT_REVIEW_THRESHOLD_SECONDS,
) -> list[Path]:
    """Transform every available Jolpica Bronze round for one season."""
    config = config or get_config()

    bronze_season_dir = (
        config.bronze_dir
        / "jolpica"
        / f"season={int(season)}"
    )

    if not bronze_season_dir.is_dir():
        raise JolpicaSilverError(
            f"No Bronze data found for season {season}: "
            f"{bronze_season_dir}"
        )

    round_directories = sorted(
        path
        for path in bronze_season_dir.glob("round=*")
        if path.is_dir()
    )

    if not round_directories:
        raise JolpicaSilverError(
            f"No Bronze round partitions found for season {season}."
        )

    output_paths = []

    for round_directory in round_directories:
        round_label = round_directory.name.removeprefix("round=")

        try:
            round_number = int(round_label)
        except ValueError as exc:
            raise JolpicaSilverError(
                f"Invalid Bronze round directory: {round_directory}"
            ) from exc

        bronze_file = round_directory / "laps.parquet"

        if not bronze_file.is_file():
            raise JolpicaSilverError(
                f"Bronze laps file missing: {bronze_file}"
            )

        output_path = clean_round_laps(
            season=season,
            round_number=round_number,
            config=config,
            review_threshold_seconds=review_threshold_seconds,
        )

        output_paths.append(output_path)

    return output_paths

