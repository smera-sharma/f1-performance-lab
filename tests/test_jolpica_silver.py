
"""Unit tests for Jolpica Silver-layer transformations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1pipe.clean.jolpica_silver import (
    JolpicaSilverError,
    clean_round_laps,
    clean_season_laps,
    round_silver_path,
    transform_bronze_laps,
)
from f1pipe.config import get_config


def sample_bronze_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024, 2024, 2024],
            "round_number": [8, 8, 8],
            "event_name": [" Monaco Grand Prix ", " Monaco Grand Prix ", " Monaco Grand Prix "],
            "circuit_id": [" MONACO ", " MONACO ", " MONACO "],
            "lap_number": [1, 2, 3],
            "driver_id": [" MAX_VERSTAPPEN ", " MAX_VERSTAPPEN ", " LECLERC "],
            "lap_time": ["1:20.123", "2:50.266", "1:21.456"],
            "position": [1, 1, None],
            "session_type": ["R", "R", "R"],
            "source": ["jolpica", "jolpica", "jolpica"],
            "ingested_at_utc": [
                "2024-05-26T15:00:00Z",
                "2024-05-26T15:00:00Z",
                "2024-05-26T15:00:00Z",
            ],
        }
    )


class TestJolpicaSilver(unittest.TestCase):
    def test_transforms_and_normalizes_bronze_data(self):
        result = transform_bronze_laps(sample_bronze_data())

        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[0, "driver_id"], "max_verstappen")
        self.assertEqual(result.loc[0, "event_name"], "Monaco Grand Prix")
        self.assertEqual(result.loc[0, "circuit_id"], "monaco")
        self.assertAlmostEqual(result.loc[0, "lap_time_seconds"], 80.123)
        self.assertEqual(result.loc[0, "lap_time_raw"], "1:20.123")
        self.assertEqual(result.loc[0, "timing_quality_flag"], "ok")

    def test_preserves_unusual_valid_time_and_flags_review(self):
        result = transform_bronze_laps(sample_bronze_data())

        row = result.loc[result["lap_number"] == 2].iloc[0]
        self.assertAlmostEqual(row["lap_time_seconds"], 170.266)
        self.assertEqual(row["timing_quality_flag"], "review")
        self.assertEqual(len(result), 3)

    def test_position_is_nullable_integer(self):
        result = transform_bronze_laps(sample_bronze_data())

        self.assertEqual(str(result["position"].dtype), "Int64")
        self.assertTrue(pd.isna(result.loc[result["driver_id"] == "leclerc", "position"].iloc[0]))

    def test_timestamp_is_utc_aware(self):
        result = transform_bronze_laps(sample_bronze_data())

        self.assertEqual(str(result["ingested_at_utc"].dtype), "datetime64[ns, UTC]")

    def test_drops_hive_round_column(self):
        bronze = sample_bronze_data()
        bronze["round"] = 8

        result = transform_bronze_laps(bronze)

        self.assertNotIn("round", result.columns)

    def test_rejects_malformed_lap_time(self):
        bronze = sample_bronze_data()
        bronze.loc[0, "lap_time"] = "not-a-time"

        with self.assertRaises(JolpicaSilverError):
            transform_bronze_laps(bronze)

    def test_rejects_missing_lap_time(self):
        bronze = sample_bronze_data()
        bronze.loc[0, "lap_time"] = None

        with self.assertRaises(JolpicaSilverError):
            transform_bronze_laps(bronze)

    def test_rejects_duplicate_driver_lap_key(self):
        bronze = sample_bronze_data()
        duplicate = bronze.iloc[[0]].copy()
        bronze = pd.concat([bronze, duplicate], ignore_index=True)

        with self.assertRaises(JolpicaSilverError):
            transform_bronze_laps(bronze)

    def test_rejects_missing_required_column(self):
        bronze = sample_bronze_data().drop(columns=["driver_id"])

        with self.assertRaises(JolpicaSilverError):
            transform_bronze_laps(bronze)

    def test_rejects_invalid_review_threshold(self):
        with self.assertRaises(JolpicaSilverError):
            transform_bronze_laps(
                sample_bronze_data(),
                review_threshold_seconds=0,
            )

    def test_builds_expected_silver_path(self):
        path = round_silver_path(Path("data/silver"), 2024, 8)

        self.assertEqual(
            path,
            Path("data/silver/jolpica/season=2024/round=08/laps.parquet"),
        )

    def test_writes_silver_without_modifying_bronze(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = get_config(temporary)
            config.ensure_directories()

            bronze_path = (
                config.bronze_dir
                / "jolpica"
                / "season=2024"
                / "round=08"
                / "laps.parquet"
            )
            bronze_path.parent.mkdir(parents=True, exist_ok=True)

            original = sample_bronze_data()
            original.to_parquet(bronze_path, index=False)
            original_bytes = bronze_path.read_bytes()

            output = clean_round_laps(2024, 8, config=config)

            self.assertTrue(output.is_file())
            self.assertEqual(bronze_path.read_bytes(), original_bytes)

            silver = duckdb.query(
                "SELECT * FROM read_parquet(?)",
                params=[str(output)],
            ).df()

            self.assertEqual(len(silver), 3)
            self.assertIn("lap_time_seconds", silver.columns)
            self.assertNotIn("lap_time", silver.columns)

    def test_batch_processes_all_available_rounds(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = get_config(temporary)

            for round_number in (1, 8):
                bronze_path = (
                    config.bronze_dir
                    / "jolpica"
                    / "season=2024"
                    / f"round={round_number:02d}"
                    / "laps.parquet"
                )
                bronze_path.parent.mkdir(parents=True, exist_ok=True)
                sample_bronze_data().assign(
                    round_number=round_number
                ).to_parquet(bronze_path, index=False)

            outputs = clean_season_laps(2024, config=config)

            self.assertEqual(len(outputs), 2)
            self.assertTrue(all(path.is_file() for path in outputs))

    def test_batch_rejects_missing_season(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = get_config(temporary)

            with self.assertRaises(JolpicaSilverError):
                clean_season_laps(2024, config=config)

    def test_batch_rejects_round_without_laps_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = get_config(temporary)

            round_dir = (
                config.bronze_dir
                / "jolpica"
                / "season=2024"
                / "round=01"
            )
            round_dir.mkdir(parents=True)

            with self.assertRaises(JolpicaSilverError):
                clean_season_laps(2024, config=config)



if __name__ == "__main__":
    unittest.main()
