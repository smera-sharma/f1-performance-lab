"""Unit tests for f1pipe.ingest.jolpica_ingest (mocked, no live API calls)."""

from __future__ import annotations

import email.utils
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import duckdb

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from f1pipe.config import get_config
from f1pipe.ingest.jolpica_ingest import (
    BRONZE_LAPS_COLUMNS,
    MIN_REQUEST_DELAY_SECONDS,
    JolpicaCalendarRace,
    JolpicaIngestError,
    build_calendar_url,
    build_laps_url,
    fetch_season_calendar,
    ingest_round_laps,
    ingest_season_laps,
    main,
    round_output_dir,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _make_payload(
    *,
    season: int = 2024,
    round_number: int = 8,
    total: int | str = 2,
    limit: int = 100,
    offset: int = 0,
    laps: list[dict] | None = None,
    event_name: str = "Monaco Grand Prix",
    circuit_id: str = "monaco",
) -> dict:
    if laps is None:
        laps = [
            {
                "number": "1",
                "Timings": [
                    {"driverId": "leclerc", "position": "1", "time": "1:24.624"},
                    {"driverId": "piastri", "position": "2", "time": "1:25.100"},
                ],
            }
        ]
    return {
        "MRData": {
            "series": "f1",
            "limit": str(limit),
            "offset": str(offset),
            "total": str(total),
            "RaceTable": {
                "season": str(season),
                "round": str(round_number),
                "Races": [
                    {
                        "season": str(season),
                        "round": str(round_number),
                        "raceName": event_name,
                        "Circuit": {
                            "circuitId": circuit_id,
                            "circuitName": "Circuit de Monaco",
                        },
                        "Laps": laps,
                    }
                ],
            },
        }
    }


def _json_response(payload: dict) -> _FakeHTTPResponse:
    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


def _make_calendar_payload(
    *,
    season: int = 2024,
    races: list[dict] | None = None,
) -> dict:
    if races is None:
        races = [
            {
                "season": str(season),
                "round": "1",
                "raceName": "Bahrain Grand Prix",
                "Circuit": {"circuitId": "bahrain", "circuitName": "Bahrain International Circuit"},
                "date": f"{season}-03-02",
            },
            {
                "season": str(season),
                "round": "2",
                "raceName": "Saudi Arabian Grand Prix",
                "Circuit": {"circuitId": "jeddah", "circuitName": "Jeddah Corniche Circuit"},
                "date": f"{season}-03-09",
            },
            {
                "season": str(season),
                "round": "3",
                "raceName": "Australian Grand Prix",
                "Circuit": {"circuitId": "albert_park", "circuitName": "Albert Park"},
                "date": f"{season}-03-24",
            },
        ]
    return {
        "MRData": {
            "series": "f1",
            "total": str(len(races)),
            "RaceTable": {
                "season": str(season),
                "Races": races,
            },
        }
    }


class TestJolpicaIngest(unittest.TestCase):
    def test_build_laps_url(self) -> None:
        self.assertEqual(
            build_laps_url(2024, 8, limit=100, offset=200),
            "https://api.jolpi.ca/ergast/f1/2024/8/laps.json?limit=100&offset=200",
        )

    def test_single_page_ingestion_writes_parquet_with_expected_schema(self) -> None:
        payload = _make_payload(total=2)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                return_value=_json_response(payload),
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            expected_path = round_output_dir(cfg.bronze_dir, 2024, 8) / "laps.parquet"
            self.assertEqual(artifact.output_path, expected_path)
            self.assertTrue(expected_path.is_file())
            self.assertEqual(artifact.pages_fetched, 1)
            self.assertEqual(artifact.total_records_retrieved, 2)
            self.assertEqual(artifact.unique_records, 2)
            self.assertEqual(artifact.api_total, 2)
            self.assertEqual(artifact.event_name, "Monaco Grand Prix")
            self.assertEqual(artifact.circuit_id, "monaco")

            con = duckdb.connect()
            try:
                df = con.execute(
                    "SELECT * FROM read_parquet(?, hive_partitioning=false)",
                    [expected_path.as_posix()],
                ).df()
            finally:
                con.close()

            self.assertEqual(list(df.columns), BRONZE_LAPS_COLUMNS)
            self.assertEqual(len(df), 2)
            self.assertEqual(df.loc[0, "lap_time"], "1:24.624")
            self.assertEqual(df.loc[0, "session_type"], "R")
            self.assertEqual(df.loc[0, "source"], "jolpica")
            self.assertEqual(int(df.loc[0, "position"]), 1)

    def test_multi_page_pagination_and_split_lap(self) -> None:
        # 102 total records:
        # Page 1 (offset=0): laps 1..49 (2 drivers each = 98) + lap 50 partial (2 drivers) = 100
        # Page 2 (offset=100): lap 50 remaining (2 drivers) = 2
        page1_laps = [
            {
                "number": str(lap_num),
                "Timings": [
                    {"driverId": "leclerc", "position": "1", "time": "1:15.000"},
                    {"driverId": "piastri", "position": "2", "time": "1:15.500"},
                ],
            }
            for lap_num in range(1, 50)
        ]
        page1_laps.append(
            {
                "number": "50",
                "Timings": [
                    {"driverId": "leclerc", "position": "1", "time": "1:14.900"},
                    {"driverId": "piastri", "position": "2", "time": "1:15.100"},
                ],
            }
        )
        page2_laps = [
            {
                "number": "50",
                "Timings": [
                    {"driverId": "sainz", "position": "3", "time": "1:15.300"},
                    {"driverId": "norris", "position": "4", "time": "1:15.400"},
                ],
            }
        ]

        requested_urls: list[str] = []

        def fake_urlopen(request, timeout=30.0):
            requested_urls.append(request.full_url)
            if "offset=0" in request.full_url:
                return _json_response(_make_payload(total=102, offset=0, laps=page1_laps))
            if "offset=100" in request.full_url:
                return _json_response(_make_payload(total=102, offset=100, laps=page2_laps))
            raise AssertionError(f"Unexpected URL requested: {request.full_url}")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(len(requested_urls), 2)
            self.assertIn("offset=0", requested_urls[0])
            self.assertIn("offset=100", requested_urls[1])
            self.assertEqual(artifact.pages_fetched, 2)
            self.assertEqual(artifact.total_records_retrieved, 102)
            self.assertEqual(artifact.unique_records, 102)
            self.assertEqual(mock_sleep.call_count, 1)
            self.assertAlmostEqual(mock_sleep.call_args.args[0], MIN_REQUEST_DELAY_SECONDS, delta=0.05)

            con = duckdb.connect()
            try:
                lap50 = con.execute(
                    "SELECT driver_id, position FROM read_parquet(?) WHERE lap_number = 50 ORDER BY position",
                    [artifact.output_path.as_posix()],
                ).df()
            finally:
                con.close()

            self.assertEqual(
                list(lap50["driver_id"]),
                ["leclerc", "piastri", "sainz", "norris"],
            )

    def test_deduplicates_overlapping_records_when_total_matches(self) -> None:
        # Page 1 returns 100 unique records (laps 1..50, 2 drivers each)
        # Page 2 overlaps with 1 duplicate from lap 50 plus 1 new record -> 101 unique == total 101
        page1_laps = [
            {
                "number": str(lap_num),
                "Timings": [
                    {"driverId": "leclerc", "position": "1", "time": "1:15.000"},
                    {"driverId": "piastri", "position": "2", "time": "1:15.500"},
                ],
            }
            for lap_num in range(1, 51)
        ]
        page2_laps = [
            {
                "number": "50",
                "Timings": [
                    {"driverId": "piastri", "position": "2", "time": "1:15.500"},
                    {"driverId": "sainz", "position": "3", "time": "1:15.700"},
                ],
            }
        ]

        def fake_urlopen(request, timeout=30.0):
            if "offset=0" in request.full_url:
                return _json_response(_make_payload(total=101, offset=0, laps=page1_laps))
            return _json_response(_make_payload(total=101, offset=100, laps=page2_laps))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep"),
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(artifact.total_records_retrieved, 102)
            self.assertEqual(artifact.unique_records, 101)
            self.assertEqual(artifact.api_total, 101)

            con = duckdb.connect()
            try:
                count = con.execute(
                    "SELECT COUNT(*) FROM read_parquet(?)",
                    [artifact.output_path.as_posix()],
                ).fetchone()[0]
            finally:
                con.close()
            self.assertEqual(count, 101)

    def test_empty_response_body_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                return_value=_FakeHTTPResponse(b""),
            ):
                with self.assertRaises(JolpicaIngestError):
                    ingest_round_laps(2024, 8, config=cfg)

    def test_empty_races_payload_raises(self) -> None:
        empty_payload = {
            "MRData": {
                "total": "0",
                "RaceTable": {"season": "2024", "round": "8", "Races": []},
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                return_value=_json_response(empty_payload),
            ):
                with self.assertRaises(JolpicaIngestError):
                    ingest_round_laps(2024, 8, config=cfg)

    def test_http_failure_raises(self) -> None:
        http_err = urllib.error.HTTPError(
            url="https://api.jolpi.ca/ergast/f1/2024/8/laps.json?limit=100&offset=0",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b""),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=http_err),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                with self.assertRaises(JolpicaIngestError) as ctx:
                    ingest_round_laps(2024, 8, config=cfg)
            self.assertIn("503", str(ctx.exception))
            self.assertEqual(
    [c.args[0] for c in mock_sleep.call_args_list],
    [MIN_REQUEST_DELAY_SECONDS, 2.0, 4.0],
)

    def test_malformed_and_missing_fields_raise(self) -> None:
        bad_payloads = [
            b"not-valid-json",
            json.dumps({"unexpected": {}}).encode("utf-8"),
            json.dumps({"MRData": {"total": "abc", "RaceTable": {"Races": []}}}).encode("utf-8"),
            json.dumps(
                _make_payload(
                    total=1,
                    laps=[{"number": "1", "Timings": [{"position": "1", "time": "1:20.000"}]}],
                )
            ).encode("utf-8"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            for body in bad_payloads:
                with patch(
                    "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                    return_value=_FakeHTTPResponse(body),
                ):
                    with self.assertRaises(JolpicaIngestError):
                        ingest_round_laps(2024, 8, config=cfg)

    def test_final_record_count_validation_failure_prevents_write(self) -> None:
        # API reports total=3, but only 2 timing records are returned on the single page
        payload = _make_payload(total=3)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with patch(
                "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                return_value=_json_response(payload),
            ):
                with self.assertRaises(JolpicaIngestError) as ctx:
                    ingest_round_laps(2024, 8, config=cfg)

            self.assertIn("validation failed", str(ctx.exception))
            expected_path = round_output_dir(cfg.bronze_dir, 2024, 8) / "laps.parquet"
            self.assertFalse(expected_path.exists())

    def test_cli_prints_summary(self) -> None:
        payload = _make_payload(total=2)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            stdout = io.StringIO()
            with (
                patch("f1pipe.ingest.jolpica_ingest.get_config", return_value=cfg),
                patch(
                    "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                    return_value=_json_response(payload),
                ),
                patch("sys.stdout", stdout),
            ):
                exit_code = main(["--season", "2024", "--round", "8"])

            self.assertEqual(exit_code, 0)
            output = stdout.getvalue()
            self.assertIn("2024 Round 8", output)
            self.assertIn("Monaco Grand Prix", output)
            self.assertIn("Pages Fetched:", output)
            self.assertIn("Unique Records:", output)

    def test_build_calendar_url_and_fetch_season_calendar(self) -> None:
        self.assertEqual(
            build_calendar_url(2024),
            "https://api.jolpi.ca/ergast/f1/2024.json",
        )
        # Out-of-order rounds should be returned sorted by round number
        payload = _make_calendar_payload(
            season=2024,
            races=[
                {
                    "season": "2024",
                    "round": "8",
                    "raceName": "Monaco Grand Prix",
                    "Circuit": {"circuitId": "monaco"},
                    "date": "2024-05-26",
                },
                {
                    "season": "2024",
                    "round": "1",
                    "raceName": "Bahrain Grand Prix",
                    "Circuit": {"circuitId": "bahrain"},
                    "date": "2024-03-02",
                },
            ],
        )
        with patch(
            "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
            return_value=_json_response(payload),
        ):
            calendar = fetch_season_calendar(2024)

        self.assertEqual(
            calendar,
            [
                JolpicaCalendarRace(
                    season=2024,
                    round=1,
                    race_name="Bahrain Grand Prix",
                    circuit_id="bahrain",
                    date=date(2024, 3, 2),
                ),
                JolpicaCalendarRace(
                    season=2024,
                    round=8,
                    race_name="Monaco Grand Prix",
                    circuit_id="monaco",
                    date=date(2024, 5, 26),
                ),
            ],
        )

    def test_fetch_season_calendar_rejects_empty_or_malformed(self) -> None:
        bad = [
            _make_calendar_payload(season=2024, races=[]),
            _make_calendar_payload(
                season=2024,
                races=[{"season": "2024", "round": "1", "raceName": "Bahrain", "Circuit": {"circuitId": "bahrain"}, "date": "bad-date"}],
            ),
        ]
        for payload in bad:
            with patch(
                "f1pipe.ingest.jolpica_ingest.urllib.request.urlopen",
                return_value=_json_response(payload),
            ):
                with self.assertRaises(JolpicaIngestError):
                    fetch_season_calendar(2024)

    def test_ingest_season_laps_completed_rounds_and_delay(self) -> None:
        calendar_payload = _make_calendar_payload(season=2024)

        def fake_urlopen(request, timeout=30.0):
            url = request.full_url
            if url.endswith("/f1/2024.json"):
                return _json_response(calendar_payload)
            if "/f1/2024/1/laps.json" in url:
                return _json_response(
                    _make_payload(season=2024, round_number=1, total=2, event_name="Bahrain Grand Prix", circuit_id="bahrain")
                )
            if "/f1/2024/2/laps.json" in url:
                return _json_response(
                    _make_payload(season=2024, round_number=2, total=2, event_name="Saudi Arabian Grand Prix", circuit_id="jeddah")
                )
            raise AssertionError(f"Unexpected URL requested: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                # Round 3 is on 2024-03-24, so as_of_date=2024-03-10 skips Round 3
                # Passing 0.25 must still enforce MIN_REQUEST_DELAY_SECONDS (1.5s)
                summary = ingest_season_laps(
                    2024,
                    config=cfg,
                    request_delay=0.25,
                    as_of_date=date(2024, 3, 10),
                )

            self.assertTrue(summary.is_complete_success)
            self.assertEqual(summary.total_calendar_rounds, 3)
            self.assertEqual(summary.completed_calendar_rounds, 2)
            self.assertEqual(summary.attempted_rounds, [1, 2])
            self.assertEqual([r.round_number for r in summary.succeeded_rounds], [1, 2])
            self.assertEqual(summary.failed_rounds, [])
            self.assertEqual(summary.skipped_rounds, [3])
            self.assertEqual(summary.total_timing_records, 4)
            self.assertEqual(
                summary.output_paths,
                [
                    round_output_dir(cfg.bronze_dir, 2024, 1) / "laps.parquet",
                    round_output_dir(cfg.bronze_dir, 2024, 2) / "laps.parquet",
                ],
            )
            for path in summary.output_paths:
                          self.assertTrue(path.is_file())

            # Calendar -> Round 1 and Round 1 -> Round 2
            self.assertEqual(mock_sleep.call_count, 2)

            for call in mock_sleep.call_args_list:
                self.assertGreater(call.args[0], 0)
                self.assertLessEqual(
                    call.args[0],
                    MIN_REQUEST_DELAY_SECONDS,
                )

    def test_ingest_season_laps_reports_failure_and_allows_retry(self) -> None:
        calendar_payload = _make_calendar_payload(season=2024)
        fail_round_2 = True

        def fake_urlopen(request, timeout=30.0):
            url = request.full_url
            if url.endswith("/f1/2024.json"):
                return _json_response(calendar_payload)
            if "/f1/2024/1/laps.json" in url:
                return _json_response(
                    _make_payload(season=2024, round_number=1, total=2, event_name="Bahrain Grand Prix", circuit_id="bahrain")
                )
            if "/f1/2024/2/laps.json" in url:
                if fail_round_2:
                    raise urllib.error.HTTPError(url=url, code=503, msg="Service Unavailable", hdrs=None, fp=io.BytesIO(b""))
                return _json_response(
                    _make_payload(season=2024, round_number=2, total=2, event_name="Saudi Arabian Grand Prix", circuit_id="jeddah")
                )
            if "/f1/2024/3/laps.json" in url:
                return _json_response(
                    _make_payload(season=2024, round_number=3, total=2, event_name="Australian Grand Prix", circuit_id="albert_park")
                )
            raise AssertionError(f"Unexpected URL requested: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep"),
            ):
                summary = ingest_season_laps(2024, config=cfg, as_of_date=date(2024, 4, 1))

            self.assertFalse(summary.is_complete_success)
            self.assertEqual([r.round_number for r in summary.succeeded_rounds], [1, 3])
            self.assertEqual(len(summary.failed_rounds), 1)
            self.assertEqual(summary.failed_rounds[0].round_number, 2)
            self.assertIn("503", summary.failed_rounds[0].error)
            self.assertEqual(summary.total_timing_records, 4)

            # Retry only missing/failed rounds using skip_existing=True
            fail_round_2 = False
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep"),
            ):
                retry_summary = ingest_season_laps(
                    2024,
                    config=cfg,
                    as_of_date=date(2024, 4, 1),
                    skip_existing=True,
                )

            self.assertTrue(retry_summary.is_complete_success)
            self.assertEqual(retry_summary.attempted_rounds, [2])
            self.assertEqual([r.round_number for r in retry_summary.succeeded_rounds], [2])
            self.assertEqual(retry_summary.failed_rounds, [])
            self.assertTrue((round_output_dir(cfg.bronze_dir, 2024, 2) / "laps.parquet").is_file())

    def test_cli_all_rounds_success_and_partial_failure_exit_codes(self) -> None:
        calendar_payload = _make_calendar_payload(season=2024)

        def fake_urlopen_all_ok(request, timeout=30.0):
            url = request.full_url
            if url.endswith("/f1/2024.json"):
                return _json_response(calendar_payload)
            return _json_response(_make_payload(season=2024, total=2))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            stdout = io.StringIO()
            with (
                patch("f1pipe.ingest.jolpica_ingest.get_config", return_value=cfg),
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen_all_ok),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep"),
                patch("sys.stdout", stdout),
            ):
                exit_code = main(["--season", "2024", "--all-rounds"])

            self.assertEqual(exit_code, 0)
            output = stdout.getvalue()
            self.assertIn("Total Calendar Rounds:    3", output)
            self.assertIn("Total Timing Records:     6", output)
            self.assertIn("COMPLETE SUCCESS", output)

        def fake_urlopen_partial_fail(request, timeout=30.0):
            url = request.full_url
            if url.endswith("/f1/2024.json"):
                return _json_response(calendar_payload)
            if "/f1/2024/2/laps.json" in url:
                raise TimeoutError("timed out")
            return _json_response(_make_payload(season=2024, total=2))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            stdout = io.StringIO()
            with (
                patch("f1pipe.ingest.jolpica_ingest.get_config", return_value=cfg),
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen_partial_fail),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep"),
                patch("sys.stdout", stdout),
            ):
                exit_code = main(["--season", "2024", "--all-rounds"])

            self.assertEqual(exit_code, 1)
            output = stdout.getvalue()
            self.assertIn("INCOMPLETE", output)
            self.assertIn("--season 2024 --rounds 2", output)

    def test_retry_429_numeric_retry_after_recovers_without_double_sleep(self) -> None:
        payload = _make_payload(total=2)
        calls = 0

        def fake_urlopen(request, timeout=30.0):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise urllib.error.HTTPError(
                    url=request.full_url,
                    code=429,
                    msg="Too Many Requests",
                    hdrs={"Retry-After": "4"},
                    fp=io.BytesIO(b""),
                )
            return _json_response(payload)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(calls, 2)
            self.assertEqual(artifact.unique_records, 2)
            # Only the Retry-After sleep (4.0s), no extra 1.5s stacked before the retry
            mock_sleep.assert_called_once_with(4.0)

    def test_retry_429_http_date_retry_after_recovers(self) -> None:
        payload = _make_payload(total=2)
        retry_dt = datetime.now(timezone.utc) + timedelta(seconds=5)
        retry_http_date = email.utils.format_datetime(retry_dt, usegmt=True)
        calls = 0

        def fake_urlopen(request, timeout=30.0):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise urllib.error.HTTPError(
                    url=request.full_url,
                    code=429,
                    msg="Too Many Requests",
                    hdrs={"Retry-After": retry_http_date},
                    fp=io.BytesIO(b""),
                )
            return _json_response(payload)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(calls, 2)
            self.assertEqual(artifact.unique_records, 2)
            self.assertEqual(mock_sleep.call_count, 1)
            self.assertGreaterEqual(mock_sleep.call_args.args[0], 3.0)
            self.assertLessEqual(mock_sleep.call_args.args[0], 6.0)

    def test_retry_5xx_recovery_and_exhausted_retries(self) -> None:
        payload = _make_payload(total=2)
        calls = 0

        def fake_recover(request, timeout=30.0):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise urllib.error.HTTPError(
                    url=request.full_url,
                    code=503,
                    msg="Service Unavailable",
                    hdrs=None,
                    fp=io.BytesIO(b""),
                )
            return _json_response(payload)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_recover),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg, max_retries=3)

            self.assertEqual(calls, 3)
            self.assertEqual(artifact.unique_records, 2)
            self.assertEqual(
    [c.args[0] for c in mock_sleep.call_args_list],
    [MIN_REQUEST_DELAY_SECONDS, 2.0],
)

        exhaust_calls = 0

        def fake_always_502(request, timeout=30.0):
            nonlocal exhaust_calls
            exhaust_calls += 1
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=502,
                msg="Bad Gateway",
                hdrs=None,
                fp=io.BytesIO(b""),
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_always_502),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                with self.assertRaises(JolpicaIngestError) as ctx:
                    ingest_round_laps(2024, 8, config=cfg, max_retries=3)

            self.assertEqual(exhaust_calls, 4)
            self.assertIn("502", str(ctx.exception))
            self.assertEqual(
    [c.args[0] for c in mock_sleep.call_args_list],
    [MIN_REQUEST_DELAY_SECONDS, 2.0, 4.0],
)
    def test_retry_timeout_recovery_and_exhausted_retries(self) -> None:
        payload = _make_payload(total=2)
        calls = 0

        def fake_timeout_then_ok(request, timeout=30.0):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("timed out")
            return _json_response(payload)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_timeout_then_ok),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                artifact = ingest_round_laps(2024, 8, config=cfg, max_retries=3)

            self.assertEqual(calls, 2)
            self.assertEqual(artifact.unique_records, 2)
            mock_sleep.assert_called_once_with(MIN_REQUEST_DELAY_SECONDS)

        exhaust_calls = 0

        def fake_always_timeout(request, timeout=30.0):
            nonlocal exhaust_calls
            exhaust_calls += 1
            raise TimeoutError("timed out")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_always_timeout),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                with self.assertRaises(JolpicaIngestError) as ctx:
                    ingest_round_laps(2024, 8, config=cfg, max_retries=3)

            self.assertEqual(exhaust_calls, 4)
            self.assertIn("timed out", str(ctx.exception))
            self.assertEqual(
    [c.args[0] for c in mock_sleep.call_args_list],
    [MIN_REQUEST_DELAY_SECONDS, 2.0, 4.0],
)
    def test_http_404_fails_immediately_without_retry(self) -> None:
        calls = 0

        def fake_404(request, timeout=30.0):
            nonlocal calls
            calls += 1
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=404,
                msg="Not Found",
                hdrs=None,
                fp=io.BytesIO(b""),
            )

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_404),
                patch("f1pipe.ingest.jolpica_ingest.time.sleep") as mock_sleep,
            ):
                with self.assertRaises(JolpicaIngestError) as ctx:
                    ingest_round_laps(2024, 8, config=cfg, max_retries=3)

            self.assertEqual(calls, 1)
            mock_sleep.assert_not_called()
            self.assertIn("404", str(ctx.exception))

    def test_all_existing_rounds_skip_existing_is_complete_success(self) -> None:
        calendar_payload = _make_calendar_payload(season=2024)

        def fake_urlopen(request, timeout=30.0):
            if request.full_url.endswith("/f1/2024.json"):
                return _json_response(calendar_payload)
            raise AssertionError(f"Should not fetch laps when all rounds exist: {request.full_url}")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            for rnd in (1, 2, 3):
                path = round_output_dir(cfg.bronze_dir, 2024, rnd) / "laps.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"existing-parquet")

            stdout = io.StringIO()
            with (
                patch("f1pipe.ingest.jolpica_ingest.get_config", return_value=cfg),
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("sys.stdout", stdout),
            ):
                summary = ingest_season_laps(
                    2024,
                    config=cfg,
                    as_of_date=date(2024, 4, 1),
                    skip_existing=True,
                )
                self.assertTrue(summary.is_complete_success)
                self.assertEqual(summary.attempted_rounds, [])
                self.assertEqual(summary.failed_rounds, [])
                self.assertEqual(summary.skipped_rounds, [1, 2, 3])

                exit_code = main(["--season", "2024", "--all-rounds", "--skip-existing"])

            self.assertEqual(exit_code, 0)
            self.assertIn("COMPLETE SUCCESS", stdout.getvalue())

    def test_atomic_parquet_replace_and_cleanup_on_failure(self) -> None:
        payload = _make_payload(total=2)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = get_config(tmp)
            out_dir = round_output_dir(cfg.bronze_dir, 2024, 8)
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / "laps.parquet"
            target.write_bytes(b"ORIGINAL_VALID_PARQUET")

            # Simulate write failure: original file must remain untouched and temp files cleaned up
            with (
                patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", return_value=_json_response(payload)),
                patch("f1pipe.ingest.jolpica_ingest.write_bronze_parquet", side_effect=RuntimeError("disk write failed")),
            ):
                with self.assertRaises(RuntimeError):
                    ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(target.read_bytes(), b"ORIGINAL_VALID_PARQUET")
            self.assertEqual(list(out_dir.glob("*.tmp.parquet")), [])

            # Successful write atomically replaces the file and leaves no temp files
            with patch("f1pipe.ingest.jolpica_ingest.urllib.request.urlopen", return_value=_json_response(payload)):
                artifact = ingest_round_laps(2024, 8, config=cfg)

            self.assertEqual(artifact.output_path, target)
            self.assertNotEqual(target.read_bytes(), b"ORIGINAL_VALID_PARQUET")
            self.assertEqual(list(out_dir.glob("*.tmp.parquet")), [])


if __name__ == "__main__":
    unittest.main()
