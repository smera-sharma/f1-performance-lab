"""Build analytical Gold datasets from Jolpica Silver lap timings."""

from __future__ import annotations
import os
import tempfile
from pathlib import Path

import duckdb

import pandas as pd
from f1pipe.config import get_config

GOLD_DRIVER_RACE_COLUMNS = [
    "season",
    "round_number",
    "event_name",
    "circuit_id",
    "session_type",
    "driver_id",
    "recorded_laps",
    "valid_laps",
    "review_laps",
    "average_lap_time_seconds",
    "median_lap_time_seconds",
    "best_lap_time_seconds",
    "lap_time_std_seconds",
    "average_recorded_position",
]
def round_gold_path(
    gold_dir: Path,
    season: int,
    round_number: int,
) -> Path:
    """Return the Gold Parquet path for one race round."""

    return (
        gold_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "driver_race_summary.parquet"
    )
def _write_parquet_atomic(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write a Parquet file atomically."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temp_name = tempfile.mkstemp(
        suffix=".parquet",
        dir=output_path.parent,
    )
    os.close(file_descriptor)

    temp_path = Path(temp_name)

    try:
        df.to_parquet(temp_path, index=False)
        os.replace(temp_path, output_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
def build_round_driver_summary(
    season: int,
    round_number: int,
    config=None,
) -> Path:
    """Build and save the Gold driver summary for one race round."""

    config = config or get_config()

    silver_path = (
        config.silver_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "laps.parquet"
    )

    if not silver_path.exists():
        raise JolpicaGoldError(
            f"Silver Parquet file not found: {silver_path}"
        )

    try:
        silver_df = duckdb.query(
            "SELECT * FROM read_parquet(?)",
            params=[str(silver_path)],
        ).df()
    except Exception as exc:
        raise JolpicaGoldError(
            f"Could not read Silver data: {silver_path}"
        ) from exc

    summary = build_driver_race_summary(silver_df)

    output_path = round_gold_path(
        config.gold_dir,
        season,
        round_number,
    )

    _write_parquet_atomic(summary, output_path)

    return output_path
def build_season_driver_summaries(
    season: int,
    config=None,
) -> list[Path]:
    """Build and save Gold driver summaries for every available round."""

    config = config or get_config()

    season_dir = (
        config.silver_dir
        / "jolpica"
        / f"season={int(season)}"
    )

    if not season_dir.exists():
        raise JolpicaGoldError(
            f"Silver season directory not found: {season_dir}"
        )

    round_dirs = sorted(season_dir.glob("round=*"))

    if not round_dirs:
        raise JolpicaGoldError(
            f"No Silver round directories found for season {season}."
        )

    output_paths = []

    for round_dir in round_dirs:
        try:
            round_number = int(round_dir.name.split("=", 1)[1])
        except (IndexError, ValueError) as exc:
            raise JolpicaGoldError(
                f"Invalid round directory: {round_dir}"
            ) from exc

        output_path = build_round_driver_summary(
            season=season,
            round_number=round_number,
            config=config,
        )

        output_paths.append(output_path)

    return output_paths

class JolpicaGoldError(ValueError):
    """Raised when Silver data cannot be safely aggregated."""


def build_driver_race_summary(
    silver_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate Silver lap records into driver-session performance metrics."""

    required = {
        "season",
        "round_number",
        "event_name",
        "circuit_id",
        "session_type",
        "driver_id",
        "lap_time_seconds",
        "position",
        "timing_quality_flag",
    }

    missing = required.difference(silver_df.columns)
    if missing:
        raise JolpicaGoldError(
            f"Silver data is missing required columns: {sorted(missing)}"
        )

    if silver_df.empty:
        raise JolpicaGoldError("Silver data cannot be empty.")

    df = silver_df.copy()

    required_non_null = required - {"position"}

    if df[list(required_non_null)].isna().any().any():
        raise JolpicaGoldError(
        "Required Gold input fields cannot contain missing values."
    )

    allowed_flags = {"ok", "review"}
    unexpected_flags = set(df["timing_quality_flag"].unique()) - allowed_flags

    if unexpected_flags:
        raise JolpicaGoldError(
            f"Unexpected timing quality flags: {sorted(unexpected_flags)}"
        )

    try:
        df["lap_time_seconds"] = pd.to_numeric(
            df["lap_time_seconds"],
            errors="raise",
        )
    except (TypeError, ValueError) as exc:
        raise JolpicaGoldError("Invalid numeric lap times.") from exc

    if (
        (~df["lap_time_seconds"].map(pd.notna)).any()
        or (df["lap_time_seconds"] <= 0).any()
    ):
        raise JolpicaGoldError("Lap times must be positive numeric values.")

    group_columns = [
        "season",
        "round_number",
        "event_name",
        "circuit_id",
        "session_type",
        "driver_id",
    ]

    rows = []

    for key, group in df.groupby(group_columns, sort=True):
        valid_times = group.loc[
            group["timing_quality_flag"] == "ok",
            "lap_time_seconds",
        ]

        review_laps = int(
            (group["timing_quality_flag"] == "review").sum()
        )

        positions = pd.to_numeric(group["position"], errors="coerce")

        row = dict(zip(group_columns, key))
        row.update(
            {
                "recorded_laps": len(group),
                "valid_laps": len(valid_times),
                "review_laps": review_laps,
                "average_lap_time_seconds": (
                    valid_times.mean() if not valid_times.empty else float("nan")
                ),
                "median_lap_time_seconds": (
                    valid_times.median() if not valid_times.empty else float("nan")
                ),
                "best_lap_time_seconds": (
                    valid_times.min() if not valid_times.empty else float("nan")
                ),
                "lap_time_std_seconds": (
                    valid_times.std(ddof=0)
                    if not valid_times.empty
                    else float("nan")
                ),
                "average_recorded_position": (
                    positions.mean() if positions.notna().any() else float("nan")
                ),
            }
        )

        rows.append(row)

    result = pd.DataFrame(rows, columns=GOLD_DRIVER_RACE_COLUMNS)

    return result.sort_values(
        ["season", "round_number", "session_type", "driver_id"]
    ).reset_index(drop=True)