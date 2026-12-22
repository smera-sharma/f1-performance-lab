
"""Unit tests for Jolpica Gold-layer aggregations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1pipe.gold.jolpica_gold import (
    JolpicaGoldError,
    build_driver_race_summary,
    build_round_driver_summary,
    build_season_driver_summaries,
    round_gold_path,
)
from f1pipe.config import get_config


def sample_silver_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2024, 2024, 2024, 2024, 2024],
            "round_number": [8, 8, 8, 8, 8],
            "event_name": ["Monaco Grand Prix"] * 5,
            "circuit_id": ["monaco"] * 5,
            "session_type": ["R", "R", "R", "R", "Q"],
            "driver_id": [
                "verstappen",
                "verstappen",
                "verstappen",
                "leclerc",
                "verstappen",
            ],
            "lap_time_seconds": [
                80.0,
                82.0,
                170.0,
                81.0,
                79.0,
            ],
            "position": [1, 1, 1, 2, 1],
            "timing_quality_flag": [
                "ok",
                "ok",
                "review",
                "ok",
                "ok",
            ],
        }
    )


class TestJolpicaGold(unittest.TestCase):
    def test_builds_driver_race_summary(self):
        result = build_driver_race_summary(sample_silver_data())

        self.assertEqual(len(result), 3)

        verstappen = result.loc[
            (result["driver_id"] == "verstappen")
            & (result["session_type"] == "R")
        ].iloc[0]

        self.assertEqual(verstappen["recorded_laps"], 3)
        self.assertEqual(verstappen["valid_laps"], 2)
        self.assertEqual(verstappen["review_laps"], 1)
        self.assertAlmostEqual(
            verstappen["average_lap_time_seconds"], 81.0
        )
        self.assertAlmostEqual(
            verstappen["median_lap_time_seconds"], 81.0
        )
        self.assertAlmostEqual(
            verstappen["best_lap_time_seconds"], 80.0
        )
        self.assertAlmostEqual(
            verstappen["lap_time_std_seconds"], 1.0
        )

    def test_keeps_race_and_qualifying_separate(self):
        result = build_driver_race_summary(sample_silver_data())

        self.assertEqual(
            set(result["session_type"]),
            {"R", "Q"},
        )

        qualifying = result.loc[
            result["session_type"] == "Q"
        ].iloc[0]

        self.assertEqual(qualifying["recorded_laps"], 1)
        self.assertAlmostEqual(
            qualifying["best_lap_time_seconds"], 79.0
        )

    def test_review_laps_are_excluded_from_timing_metrics(self):
        result = build_driver_race_summary(sample_silver_data())

        verstappen = result.loc[
            (result["driver_id"] == "verstappen")
            & (result["session_type"] == "R")
        ].iloc[0]

        self.assertAlmostEqual(
            verstappen["average_lap_time_seconds"], 81.0
        )
        self.assertNotEqual(
            verstappen["average_lap_time_seconds"], 111.0
        )

    def test_rejects_empty_input(self):
        with self.assertRaises(JolpicaGoldError):
            build_driver_race_summary(
                sample_silver_data().iloc[0:0]
            )

    def test_rejects_missing_required_column(self):
        silver = sample_silver_data().drop(
            columns=["driver_id"]
        )

        with self.assertRaises(JolpicaGoldError):
            build_driver_race_summary(silver)

    def test_rejects_invalid_lap_time(self):
        silver = sample_silver_data()
        silver.loc[0, "lap_time_seconds"] = "invalid"

        with self.assertRaises(JolpicaGoldError):
            build_driver_race_summary(silver)

    def test_rejects_unknown_quality_flag(self):
        silver = sample_silver_data()
        silver.loc[0, "timing_quality_flag"] = "unknown"

        with self.assertRaises(JolpicaGoldError):
            build_driver_race_summary(silver)

    def test_allows_missing_positions(self):
        silver = sample_silver_data()
        silver.loc[0, "position"] = None

        result = build_driver_race_summary(silver)

        verstappen = result.loc[
            (result["driver_id"] == "verstappen")
            & (result["session_type"] == "R")
        ].iloc[0]

        self.assertAlmostEqual(
            verstappen["average_recorded_position"], 1.0
        )
    def test_round_gold_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = round_gold_path(
                Path(temp_dir),
                2024,
                1,
            )

            self.assertEqual(
                path.name,
                "driver_race_summary.parquet",
            )
            self.assertIn("season=2024", str(path))
            self.assertIn("round=01", str(path))

    def test_builds_round_driver_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = get_config(Path(temp_dir))

            silver_path = (
                config.silver_dir
                / "jolpica"
                / "season=2024"
                / "round=08"
                / "laps.parquet"
            )

            silver_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            sample_silver_data().to_parquet(
                silver_path,
                index=False,
            )

            output_path = build_round_driver_summary(
                2024,
                8,
                config=config,
            )

            self.assertTrue(output_path.exists())

            result = pd.read_parquet(output_path)

            self.assertEqual(len(result), 3)
            self.assertEqual(
                result["recorded_laps"].sum(),
                5,
            )

    def test_rejects_missing_silver_round(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = get_config(Path(temp_dir))

            with self.assertRaises(JolpicaGoldError):
                build_round_driver_summary(
                    2024,
                    8,
                    config=config,
                )

    def test_builds_season_summaries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = get_config(Path(temp_dir))

            for round_number in [1, 2]:
                silver_path = (
                    config.silver_dir
                    / "jolpica"
                    / "season=2024"
                    / f"round={round_number:02d}"
                    / "laps.parquet"
                )

                silver_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                sample_silver_data().to_parquet(
                    silver_path,
                    index=False,
                )

            paths = build_season_driver_summaries(
                2024,
                config=config,
            )

            self.assertEqual(len(paths), 2)

            for path in paths:
                self.assertTrue(path.exists())

    def test_rejects_missing_season_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = get_config(Path(temp_dir))

            with self.assertRaises(JolpicaGoldError):
                build_season_driver_summaries(
                    2024,
                    config=config,
                )

if __name__ == "__main__":
    unittest.main()
