
"""Validate data quality across Jolpica Bronze and Silver layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from f1pipe.config import PipelineConfig, get_config


DUPLICATE_KEY_COLUMNS = [
    "season",
    "round_number",
    "lap_number",
    "driver_id",
]


class JolpicaValidationError(ValueError):
    """Raised when Jolpica layer validation cannot be performed."""


@dataclass
class RoundValidationReport:
    """Store data-quality validation results for one race round."""

    season: int
    round_number: int
    bronze_rows: int
    silver_rows: int
    bronze_duplicate_records: int
    silver_duplicate_records: int
    missing_driver_ids: int = 0
    missing_lap_times: int = 0
    invalid_lap_times: int = 0
    invalid_quality_flags: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when all validation checks pass."""
        return not self.issues


def _count_rows(path: Path) -> int:
    """Return the number of records in a Parquet file."""
    escaped_path = path.as_posix().replace("'", "''")

    query = (
        f"SELECT COUNT(*) FROM read_parquet('{escaped_path}')"
    )

    return int(duckdb.sql(query).fetchall()[0][0])


def _count_duplicate_records(path: Path) -> int:
    """Count extra records sharing an identical lap key."""
    escaped_path = path.as_posix().replace("'", "''")
    key_columns = ", ".join(DUPLICATE_KEY_COLUMNS)

    query = f"""
        SELECT COALESCE(SUM(record_count - 1), 0)
        FROM (
            SELECT COUNT(*) AS record_count
            FROM read_parquet('{escaped_path}')
            GROUP BY {key_columns}
            HAVING COUNT(*) > 1
        )
    """

    return int(duckdb.sql(query).fetchall()[0][0])

def _count_silver_quality_issues(path: Path) -> dict[str, int]:
    """Count missing and invalid values in Silver lap data."""
    escaped_path = path.as_posix().replace("'", "''")

    query = f"""
        SELECT
            COUNT(*) FILTER (
                WHERE driver_id IS NULL
                   OR TRIM(driver_id) = ''
            ) AS missing_driver_ids,

            COUNT(*) FILTER (
                WHERE lap_time_raw IS NULL
                   OR TRIM(lap_time_raw) = ''
            ) AS missing_lap_times,

            COUNT(*) FILTER (
                WHERE lap_time_raw IS NOT NULL
                  AND TRIM(lap_time_raw) != ''
                  AND (
                      lap_time_seconds IS NULL
                      OR lap_time_seconds <= 0
                  )
            ) AS invalid_lap_times,

            COUNT(*) FILTER (
                WHERE timing_quality_flag IS NULL
                   OR timing_quality_flag NOT IN ('ok', 'review')
            ) AS invalid_quality_flags

        FROM read_parquet('{escaped_path}')
    """

    row = duckdb.sql(query).fetchall()[0]

    return {
        "missing_driver_ids": int(row[0]),
        "missing_lap_times": int(row[1]),
        "invalid_lap_times": int(row[2]),
        "invalid_quality_flags": int(row[3]),
    }



def validate_round_layers(
    season: int,
    round_number: int,
    *,
    config: PipelineConfig | None = None,
) -> RoundValidationReport:
    """Validate Bronze and Silver data for one race round."""

    cfg = config or get_config()

    bronze_path = (
        cfg.bronze_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "laps.parquet"
    )

    silver_path = (
        cfg.silver_dir
        / "jolpica"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}"
        / "laps.parquet"
    )

    for path in (bronze_path, silver_path):
        if not path.is_file():
            raise JolpicaValidationError(
                f"Required Parquet file does not exist: {path}"
            )

    bronze_rows = _count_rows(bronze_path)
    silver_rows = _count_rows(silver_path)
    bronze_duplicates = _count_duplicate_records(bronze_path)
    silver_duplicates = _count_duplicate_records(silver_path)
    quality_issues = _count_silver_quality_issues(silver_path)
    issues = []
    for check_name, count in quality_issues.items():
     if count > 0:
        issues.append(
            f"Silver contains {count} records with {check_name}."
        )

    if bronze_rows != silver_rows:
        issues.append(
            f"Row-count mismatch: Bronze={bronze_rows}, "
            f"Silver={silver_rows}"
        )

    if bronze_duplicates > 0:
        issues.append(
            f"Bronze contains {bronze_duplicates} duplicate records."
        )

    if silver_duplicates > 0:
        issues.append(
            f"Silver contains {silver_duplicates} duplicate records."
        )

    return RoundValidationReport(
        season=int(season),
        round_number=int(round_number),
        bronze_rows=bronze_rows,
        silver_rows=silver_rows,
        bronze_duplicate_records=bronze_duplicates,
        silver_duplicate_records=silver_duplicates,
        missing_driver_ids=quality_issues["missing_driver_ids"],
missing_lap_times=quality_issues["missing_lap_times"],
invalid_lap_times=quality_issues["invalid_lap_times"],
invalid_quality_flags=quality_issues["invalid_quality_flags"],
        issues=issues,
    )
