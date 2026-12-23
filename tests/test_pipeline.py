
"""Tests for the season-level pipeline orchestrator."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from f1pipe.config import get_config
from f1pipe.pipeline import run_season_pipeline


def make_ingestion_summary(succeeded=None, skipped=None):
    """Build a lightweight mocked Bronze ingestion summary."""
    return SimpleNamespace(
        succeeded_rounds=[
            SimpleNamespace(round_number=number)
            for number in (succeeded or [])
        ],
        skipped_rounds=skipped or [],
    )


class TestSeasonPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config = get_config(Path(self.temp_dir.name))
        self.config.ensure_directories()

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("f1pipe.pipeline.build_round_driver_summary")
    @patch("f1pipe.pipeline.clean_round_laps")
    @patch("f1pipe.pipeline.ingest_season_laps")
    def test_successful_pipeline(
        self, mock_ingest, mock_silver, mock_gold
    ):
        mock_ingest.return_value = make_ingestion_summary(
            succeeded=[1, 2]
        )
        mock_silver.side_effect = [
            Path("silver_round_01.parquet"),
            Path("silver_round_02.parquet"),
        ]
        mock_gold.side_effect = [
            Path("gold_round_01.parquet"),
            Path("gold_round_02.parquet"),
        ]

        result = run_season_pipeline(
            2024, config=self.config
        )

        self.assertEqual(result.successful_rounds, [1, 2])
        self.assertEqual(result.failed_rounds, [])
        self.assertEqual(len(result.round_results), 2)
        self.assertEqual(mock_silver.call_count, 2)
        self.assertEqual(mock_gold.call_count, 2)

    @patch("f1pipe.pipeline.build_round_driver_summary")
    @patch("f1pipe.pipeline.clean_round_laps")
    @patch("f1pipe.pipeline.ingest_season_laps")
    def test_reuses_existing_bronze_round(
        self, mock_ingest, mock_silver, mock_gold
    ):
        bronze_file = (
            self.config.bronze_dir
            / "jolpica"
            / "season=2024"
            / "round=03"
            / "laps.parquet"
        )
        bronze_file.parent.mkdir(parents=True)
        bronze_file.touch()

        mock_ingest.return_value = make_ingestion_summary(
            skipped=[3]
        )
        mock_silver.return_value = Path("silver_round_03.parquet")
        mock_gold.return_value = Path("gold_round_03.parquet")

        result = run_season_pipeline(
            2024, config=self.config
        )

        self.assertEqual(result.successful_rounds, [3])
        self.assertEqual(
            result.round_results[0].bronze_status,
            "skipped_existing",
        )
        mock_silver.assert_called_once()
        mock_gold.assert_called_once()

    @patch("f1pipe.pipeline.build_round_driver_summary")
    @patch("f1pipe.pipeline.clean_round_laps")
    @patch("f1pipe.pipeline.ingest_season_laps")
    def test_silver_failure_prevents_gold(
        self, mock_ingest, mock_silver, mock_gold
    ):
        mock_ingest.return_value = make_ingestion_summary(
            succeeded=[1]
        )
        mock_silver.side_effect = ValueError(
            "Invalid Silver input"
        )

        result = run_season_pipeline(
            2024, config=self.config
        )

        self.assertEqual(result.successful_rounds, [])
        self.assertEqual(result.failed_rounds, [1])
        self.assertEqual(
            result.round_results[0].silver_status,
            "failed",
        )
        self.assertEqual(
            result.round_results[0].gold_status,
            "not_started",
        )
        mock_gold.assert_not_called()

    @patch("f1pipe.pipeline.build_round_driver_summary")
    @patch("f1pipe.pipeline.clean_round_laps")
    @patch("f1pipe.pipeline.ingest_season_laps")
    def test_gold_failure_does_not_stop_other_rounds(
        self, mock_ingest, mock_silver, mock_gold
    ):
        mock_ingest.return_value = make_ingestion_summary(
            succeeded=[1, 2]
        )
        mock_silver.side_effect = [
            Path("silver_round_01.parquet"),
            Path("silver_round_02.parquet"),
        ]
        mock_gold.side_effect = [
            ValueError("Gold calculation failed"),
            Path("gold_round_02.parquet"),
        ]

        result = run_season_pipeline(
            2024, config=self.config
        )

        self.assertEqual(result.successful_rounds, [2])
        self.assertEqual(result.failed_rounds, [1])
        self.assertEqual(
            result.round_results[0].gold_status,
            "failed",
        )
        self.assertEqual(
            result.round_results[1].gold_status,
            "success",
        )
        self.assertEqual(mock_gold.call_count, 2)


if __name__ == "__main__":
    unittest.main()
