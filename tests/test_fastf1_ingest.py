"""Unit tests for f1pipe.config and f1pipe.ingest.fastf1_ingest."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import pandas as pd
from fastf1.exceptions import DataNotLoadedError

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1pipe.config import PROJECT_ROOT, V1_SEASONS, get_config
from f1pipe.ingest.fastf1_ingest import (
    MissingSessionDataError,
    enable_fastf1_cache,
    extract_session_laps,
    extract_session_metadata,
    extract_session_results,
    extract_session_weather,
    ingest_season,
    ingest_session,
    session_output_dir,
    write_bronze_parquet,
)


def _make_fake_session() -> SimpleNamespace:
    event = {
        "RoundNumber": 8,
        "EventName": "Monaco Grand Prix",
        "OfficialEventName": "FORMULA 1 GRAND PRIX DE MONACO 2024",
        "Country": "Monaco",
        "Location": "Monte Carlo",
        "EventFormat": "conventional",
        "EventDate": pd.Timestamp("2024-05-26"),
    }
    results = pd.DataFrame(
        {
            "DriverNumber": ["16", "81"],
            "Abbreviation": ["LEC", "PIA"],
            "TeamName": ["Ferrari", "McLaren"],
            "Position": [1.0, 2.0],
            "Points": [25.0, 18.0],
        }
    )
    laps = pd.DataFrame(
        {
            "Driver": ["LEC", "PIA"],
            "DriverNumber": ["16", "81"],
            "LapNumber": [1.0, 1.0],
            "LapTime": [pd.Timedelta(seconds=75.123), pd.Timedelta(seconds=75.456)],
            "PitInTime": [pd.NaT, pd.NaT],
            "Compound": ["MEDIUM", "HARD"],
            "Time": [pd.Timestamp("2024-05-26 13:05:00"), pd.Timestamp("2024-05-26 13:05:01")],
        }
    )
    weather = pd.DataFrame(
        {
            "Time": [pd.Timedelta(minutes=1)],
            "AirTemp": [22.5],
            "TrackTemp": [41.2],
            "Rainfall": [False],
        }
    )
    return SimpleNamespace(
        event=event,
        name="Race",
        date=pd.Timestamp("2024-05-26 13:00:00"),
        total_laps=78,
        drivers=["16", "81"],
        results=results,
        laps=laps,
        weather_data=weather,
    )


class TestConfig(unittest.TestCase):
    def test_default_config_paths(self) -> None:
        cfg = get_config()
        self.assertEqual(cfg.project_root, PROJECT_ROOT)
        self.assertEqual(cfg.fastf1_cache_dir, PROJECT_ROOT / "data" / "raw" / "fastf1")
        self.assertEqual(cfg.jolpica_raw_dir, PROJECT_ROOT / "data" / "raw" / "jolpica")
        self.assertEqual(cfg.bronze_dir, PROJECT_ROOT / "data" / "bronze")
        self.assertEqual(cfg.silver_dir, PROJECT_ROOT / "data" / "silver")
        self.assertEqual(cfg.gold_dir, PROJECT_ROOT / "data" / "gold")
        self.assertEqual(V1_SEASONS, (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025))


class TestFastF1Ingest(unittest.TestCase):
    def test_enable_fastf1_cache_creates_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "fastf1_cache"
            with patch("f1pipe.ingest.fastf1_ingest.fastf1.Cache.enable_cache") as mock_enable:
                resolved = enable_fastf1_cache(cache_dir)
            self.assertTrue(resolved.is_dir())
            mock_enable.assert_called_once_with(str(resolved))

    def test_extractors_attach_lineage(self) -> None:
        fake_session = _make_fake_session()
        ts = "2026-12-19T00:00:00+00:00"

        meta = extract_session_metadata(fake_session, 2024, "R", ingested_at_utc=ts)
        results = extract_session_results(fake_session, 2024, "R", ingested_at_utc=ts)
        laps = extract_session_laps(fake_session, 2024, "R", ingested_at_utc=ts)
        weather = extract_session_weather(fake_session, 2024, "R", ingested_at_utc=ts)

        self.assertEqual(len(meta), 1)
        self.assertEqual(meta.loc[0, "round_number"], 8)
        self.assertEqual(meta.loc[0, "driver_count"], 2)

        for df in (meta, results, laps, weather):
            self.assertTrue({"season", "round_number", "event_name", "session_type", "source", "ingested_at_utc"}.issubset(df.columns))
            self.assertTrue((df["source"] == "fastf1").all())
            self.assertTrue((df["ingested_at_utc"] == ts).all())

    def test_write_bronze_parquet_roundtrip_and_object_sanitization(self) -> None:
        df = pd.DataFrame(
            {
                "Driver": ["LEC", "PIA"],
                "LapTime": [pd.Timedelta(seconds=75.123), pd.NaT],
                "Meta": [{"stint": 1}, None],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "laps.parquet"
            written = write_bronze_parquet(df, out_path)
            self.assertEqual(written, out_path)
            self.assertTrue(out_path.is_file())

            con = duckdb.connect()
            try:
                loaded = con.execute("SELECT * FROM read_parquet(?)", [out_path.as_posix()]).df()
            finally:
                con.close()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded.loc[0, "Driver"], "LEC")
            self.assertEqual(loaded.loc[0, "Meta"], "{'stint': 1}")

    def test_write_bronze_parquet_empty_columns_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "empty.parquet"
            self.assertIsNone(write_bronze_parquet(pd.DataFrame(), out_path))
            self.assertFalse(out_path.exists())

    def test_ingest_session_writes_partitioned_parquet(self) -> None:
        fake_session = _make_fake_session()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch("f1pipe.ingest.fastf1_ingest.load_session", return_value=fake_session):
                artifacts = ingest_session(2024, "Monaco", "R", config=cfg)

            expected_dir = session_output_dir(cfg.bronze_dir, 2024, 8, "Monaco Grand Prix", "R")
            self.assertEqual(artifacts.output_dir, expected_dir)
            self.assertEqual(artifacts.row_counts, {
                "session_metadata": 1,
                "results": 2,
                "laps": 2,
                "weather": 1,
            })
            for table in ("session_metadata", "results", "laps", "weather"):
                self.assertIn(table, artifacts.files)
                self.assertTrue(artifacts.files[table].is_file())

    def test_ingest_season_skips_testing_and_handles_errors(self) -> None:
        fake_schedule = pd.DataFrame(
            {
                "RoundNumber": [0, 1, 2],
                "EventName": ["Pre-Season Testing", "Bahrain Grand Prix", "Saudi Arabian Grand Prix"],
            }
        )
        fake_session = _make_fake_session()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)

            def fake_load(season, event, session_type, **kwargs):
                if event == 2:
                    raise RuntimeError("Simulated missing round")
                return fake_session

            with (
                patch("f1pipe.ingest.fastf1_ingest.fastf1.Cache.enable_cache"),
                patch("f1pipe.ingest.fastf1_ingest.fastf1.get_event_schedule", return_value=fake_schedule),
                patch("f1pipe.ingest.fastf1_ingest.load_session", side_effect=fake_load),
            ):
                artifacts = ingest_season(2024, session_types=("R",), config=cfg, stop_on_error=False)

            self.assertEqual(len(artifacts), 1)
            self.assertTrue((cfg.bronze_dir / "fastf1" / "season=2024" / "schedule.parquet").is_file())

    def test_extract_session_metadata_handles_unloaded_total_laps(self) -> None:
        base = _make_fake_session()

        class UnloadedTotalLapsSession:
            event = base.event
            name = base.name
            date = base.date
            drivers = base.drivers
            results = base.results
            laps = base.laps
            weather_data = base.weather_data

            @property
            def total_laps(self):
                raise DataNotLoadedError("total_laps not loaded")

        meta = extract_session_metadata(UnloadedTotalLapsSession(), 2024, "R")
        self.assertEqual(len(meta), 1)
        self.assertIsNone(meta.loc[0, "total_laps"])

    def test_ingest_session_succeeds_when_optional_weather_missing(self) -> None:
        base = _make_fake_session()

        class MissingWeatherSession:
            event = base.event
            name = base.name
            date = base.date
            total_laps = base.total_laps
            drivers = base.drivers
            results = base.results
            laps = base.laps

            @property
            def weather_data(self):
                raise DataNotLoadedError("weather_data not loaded")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.fastf1_ingest.load_session",
                return_value=MissingWeatherSession(),
            ):
                artifacts = ingest_session(2024, "Monaco", "R", config=cfg)

            self.assertEqual(
                artifacts.row_counts,
                {
                    "session_metadata": 1,
                    "results": 2,
                    "laps": 2,
                    "weather": 0,
                },
            )
            self.assertIn("session_metadata", artifacts.files)
            self.assertIn("results", artifacts.files)
            self.assertIn("laps", artifacts.files)
            self.assertNotIn("weather", artifacts.files)

    def test_ingest_session_raises_when_essential_laps_missing(self) -> None:
        base = _make_fake_session()

        class MissingLapsSession:
            event = base.event
            name = base.name
            date = base.date
            total_laps = base.total_laps
            drivers = base.drivers
            results = base.results
            weather_data = base.weather_data

            @property
            def laps(self):
                raise DataNotLoadedError("laps not loaded")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.fastf1_ingest.load_session",
                return_value=MissingLapsSession(),
            ):
                with self.assertRaises(MissingSessionDataError) as ctx:
                    ingest_session(2024, "Monaco", "R", config=cfg)

            self.assertIn("laps", str(ctx.exception))
            expected_dir = session_output_dir(cfg.bronze_dir, 2024, 8, "Monaco Grand Prix", "R")
            self.assertFalse(expected_dir.exists())

    def test_ingest_session_raises_when_essential_results_empty(self) -> None:
        session = _make_fake_session()
        session.results = session.results.iloc[0:0]

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch("f1pipe.ingest.fastf1_ingest.load_session", return_value=session):
                with self.assertRaises(MissingSessionDataError) as ctx:
                    ingest_session(2024, "Monaco", "R", config=cfg)

            self.assertIn("results", str(ctx.exception))
            expected_dir = session_output_dir(cfg.bronze_dir, 2024, 8, "Monaco Grand Prix", "R")
            self.assertFalse(expected_dir.exists())


if __name__ == "__main__":
    unittest.main()
