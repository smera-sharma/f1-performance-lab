
"""Tests for Jolpica Bronze and Silver validation."""

import tempfile
import unittest
from pathlib import Path

import duckdb

from f1pipe.config import get_config
from f1pipe.validate.jolpica_validation import (
    JolpicaValidationError,
    validate_round_layers,
)


class TestJolpicaValidation(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = get_config(Path(self.temp_dir.name))

        self.bronze_path = (
            self.config.bronze_dir
            / "jolpica"
            / "season=2024"
            / "round=01"
            / "laps.parquet"
        )

        self.silver_path = (
            self.config.silver_dir
            / "jolpica"
            / "season=2024"
            / "round=01"
            / "laps.parquet"
        )

        self.bronze_path.parent.mkdir(parents=True, exist_ok=True)
        self.silver_path.parent.mkdir(parents=True, exist_ok=True)

        self.bronze_df = duckdb.sql("""
            SELECT *
            FROM (
                VALUES
                    (2024, 1, 1, 'VER', '1:32.608'),
                    (2024, 1, 1, 'PER', '1:33.100'),
                    (2024, 1, 2, 'VER', '1:31.900')
            ) AS t(
                season, round_number, lap_number, driver_id, lap_time
            )
        """).df()

        self.silver_df = duckdb.sql("""
            SELECT *
            FROM (
                VALUES
                    (2024, 1, 1, 'VER', '1:32.608', 92.608, 'ok'),
                    (2024, 1, 1, 'PER', '1:33.100', 93.100, 'ok'),
                    (2024, 1, 2, 'VER', '1:31.900', 91.900, 'ok')
            ) AS t(
                season, round_number, lap_number, driver_id,
                lap_time_raw, lap_time_seconds, timing_quality_flag
            )
        """).df()

        self.write_parquet()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_parquet(self):
        self.bronze_df.to_parquet(self.bronze_path, index=False)
        self.silver_df.to_parquet(self.silver_path, index=False)

    def test_valid_matching_layers(self):
        report = validate_round_layers(2024, 1, config=self.config)

        self.assertTrue(report.is_valid)
        self.assertEqual(report.bronze_rows, 3)
        self.assertEqual(report.silver_rows, 3)
        self.assertEqual(report.bronze_duplicate_records, 0)
        self.assertEqual(report.silver_duplicate_records, 0)
        self.assertEqual(report.missing_driver_ids, 0)
        self.assertEqual(report.missing_lap_times, 0)
        self.assertEqual(report.invalid_lap_times, 0)
        self.assertEqual(report.invalid_quality_flags, 0)
        self.assertEqual(report.issues, [])

    def test_row_count_mismatch(self):
        self.silver_df = self.silver_df.iloc[:-1]
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertTrue(
            any("Row-count mismatch" in issue for issue in report.issues)
        )

    def test_bronze_duplicates_detected(self):
        self.bronze_df = self.bronze_df._append(
            self.bronze_df.iloc[[0]], ignore_index=True
        )
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.bronze_duplicate_records, 1)

    def test_silver_duplicates_detected(self):
        self.silver_df = self.silver_df._append(
            self.silver_df.iloc[[0]], ignore_index=True
        )
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.silver_duplicate_records, 1)

    def test_missing_driver_id_detected(self):
        self.silver_df.loc[0, "driver_id"] = None
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.missing_driver_ids, 1)
    def test_missing_lap_time_detected(self):
        self.silver_df.loc[0, "lap_time_raw"] = None
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.missing_lap_times, 1)


    def test_invalid_lap_time_detected(self):
        self.silver_df.loc[0, "lap_time_seconds"] = -1
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.invalid_lap_times, 1)


    def test_invalid_quality_flag_detected(self):
        self.silver_df.loc[0, "timing_quality_flag"] = "unknown"
        self.write_parquet()

        report = validate_round_layers(2024, 1, config=self.config)

        self.assertFalse(report.is_valid)
        self.assertEqual(report.invalid_quality_flags, 1)

    def test_missing_silver_file(self):
        self.silver_path.unlink()

        with self.assertRaises(JolpicaValidationError):
            validate_round_layers(2024, 1, config=self.config)


if __name__ == "__main__":
    unittest.main()
