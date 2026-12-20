"""Jolpica Bronze-layer lap timing ingestion module for F1 Performance Lab."""

from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from f1pipe.config import PipelineConfig, get_config
from f1pipe.ingest.fastf1_ingest import write_bronze_parquet

logger = logging.getLogger(__name__)

JOLPICA_CALENDAR_URL_TEMPLATE = "https://api.jolpi.ca/ergast/f1/{season}.json"
JOLPICA_LAPS_URL_TEMPLATE = (
    "https://api.jolpi.ca/ergast/f1/{season}/{round_number}/laps.json"
    "?limit={limit}&offset={offset}"
)
PAGE_LIMIT = 100
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_REQUEST_DELAY_SECONDS = 0.25
USER_AGENT = "f1-performance-lab/0.1.0"

BRONZE_LAPS_COLUMNS = [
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
]


class JolpicaIngestError(RuntimeError):
    """Raised when Jolpica API requests, payload parsing, or validation fails."""


@dataclass(frozen=True)
class IngestedJolpicaLapsArtifacts:
    """Summary of Bronze Parquet artifacts written for one Jolpica race's laps."""

    season: int
    round_number: int
    event_name: str
    circuit_id: str
    pages_fetched: int
    total_records_retrieved: int
    unique_records: int
    api_total: int
    output_path: Path


@dataclass(frozen=True)
class JolpicaCalendarRace:
    """Metadata for one race on a Jolpica season calendar."""

    season: int
    round: int
    race_name: str
    circuit_id: str
    date: date


@dataclass(frozen=True)
class FailedRoundIngest:
    """Failure details for a single round during season ingestion."""

    round_number: int
    event_name: str
    error: str


@dataclass(frozen=True)
class SeasonIngestSummary:
    """Aggregated result and validation status for season-wide Jolpica ingestion."""

    season: int
    total_calendar_rounds: int
    completed_calendar_rounds: int
    attempted_rounds: list[int]
    succeeded_rounds: list[IngestedJolpicaLapsArtifacts]
    failed_rounds: list[FailedRoundIngest]
    skipped_rounds: list[int]
    total_timing_records: int
    output_paths: list[Path]

    @property
    def is_complete_success(self) -> bool:
        """Return True only when no rounds failed and at least one round succeeded."""
        return len(self.failed_rounds) == 0 and len(self.succeeded_rounds) > 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def round_output_dir(bronze_dir: Path, season: int, round_number: int) -> Path:
    """Build deterministic Bronze partition path for Jolpica round data."""
    return bronze_dir / "jolpica" / f"season={int(season)}" / f"round={int(round_number):02d}"


def build_calendar_url(season: int) -> str:
    """Build the Jolpica Ergast-compatible season calendar endpoint URL."""
    return JOLPICA_CALENDAR_URL_TEMPLATE.format(season=int(season))


def build_laps_url(
    season: int,
    round_number: int,
    *,
    limit: int = PAGE_LIMIT,
    offset: int = 0,
) -> str:
    """Build the Jolpica Ergast-compatible lap timings endpoint URL."""
    return JOLPICA_LAPS_URL_TEMPLATE.format(
        season=int(season),
        round_number=int(round_number),
        limit=int(limit),
        offset=int(offset),
    )


def _fetch_json(url: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch and decode one JSON object from the Jolpica API."""
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status is not None and int(status) >= 400:
                raise JolpicaIngestError(
                    f"Jolpica API returned HTTP {status} for {url}"
                )
            raw_bytes = response.read()
    except urllib.error.HTTPError as exc:
        raise JolpicaIngestError(
            f"Jolpica API HTTP error {exc.code} for {url}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise JolpicaIngestError(
            f"Jolpica API request failed for {url}: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise JolpicaIngestError(
            f"Jolpica API request timed out after {timeout}s for {url}"
        ) from exc
    except OSError as exc:
        raise JolpicaIngestError(
            f"Jolpica API network error for {url}: {exc}"
        ) from exc

    if not raw_bytes or not raw_bytes.strip():
        raise JolpicaIngestError(f"Empty response body received from {url}")

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JolpicaIngestError(
            f"Malformed JSON payload received from {url}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise JolpicaIngestError(
            f"Expected JSON object at root of Jolpica response from {url}"
        )

    return payload


def fetch_laps_page(
    season: int,
    round_number: int,
    *,
    offset: int = 0,
    limit: int = PAGE_LIMIT,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch and decode one JSON page from the Jolpica lap timings endpoint."""
    url = build_laps_url(season, round_number, limit=limit, offset=offset)
    return _fetch_json(url, timeout=timeout)


def _parse_non_negative_int(value: Any, field_name: str) -> int:
    if value is None or isinstance(value, bool):
        raise JolpicaIngestError(f"Missing or invalid integer field '{field_name}': {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise JolpicaIngestError(
            f"Invalid integer field '{field_name}': {value!r}"
        ) from exc
    if parsed < 0:
        raise JolpicaIngestError(
            f"Negative integer not allowed for '{field_name}': {parsed}"
        )
    return parsed


def _parse_optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise JolpicaIngestError(f"Invalid integer field '{field_name}': {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise JolpicaIngestError(
            f"Invalid integer field '{field_name}': {value!r}"
        ) from exc


def _parse_laps_page(
    payload: dict[str, Any],
    *,
    expected_season: int,
    expected_round: int,
    ingested_at_utc: str,
) -> tuple[int, str, str, list[tuple[tuple[int, int, int, str], dict[str, Any]]]]:
    """Validate and flatten one Jolpica laps page into keyed row dictionaries."""
    mr_data = payload.get("MRData")
    if not isinstance(mr_data, dict):
        raise JolpicaIngestError("Malformed Jolpica response: missing 'MRData' object")

    api_total = _parse_non_negative_int(mr_data.get("total"), "MRData.total")

    race_table = mr_data.get("RaceTable")
    if not isinstance(race_table, dict):
        raise JolpicaIngestError("Malformed Jolpica response: missing 'MRData.RaceTable' object")

    races = race_table.get("Races")
    if not isinstance(races, list):
        raise JolpicaIngestError("Malformed Jolpica response: 'RaceTable.Races' must be a list")

    if api_total == 0 or len(races) == 0:
        raise JolpicaIngestError(
            f"No race lap timing data returned by Jolpica for "
            f"season={expected_season} round={expected_round} (MRData.total={api_total})."
        )

    race = races[0]
    if not isinstance(race, dict):
        raise JolpicaIngestError("Malformed Jolpica response: race entry must be an object")

    event_name = race.get("raceName")
    if not isinstance(event_name, str) or not event_name.strip():
        raise JolpicaIngestError("Malformed Jolpica response: missing 'raceName'")

    circuit = race.get("Circuit")
    if not isinstance(circuit, dict):
        raise JolpicaIngestError("Malformed Jolpica response: missing 'Circuit' object")

    circuit_id = circuit.get("circuitId")
    if not isinstance(circuit_id, str) or not circuit_id.strip():
        raise JolpicaIngestError("Malformed Jolpica response: missing 'Circuit.circuitId'")

    laps = race.get("Laps")
    if not isinstance(laps, list):
        raise JolpicaIngestError("Malformed Jolpica response: 'Laps' must be a list")

    keyed_rows: list[tuple[tuple[int, int, int, str], dict[str, Any]]] = []
    for lap in laps:
        if not isinstance(lap, dict):
            raise JolpicaIngestError("Malformed Jolpica response: lap entry must be an object")

        lap_number = _parse_non_negative_int(lap.get("number"), "Laps[].number")
        timings = lap.get("Timings")
        if not isinstance(timings, list):
            raise JolpicaIngestError(
                f"Malformed Jolpica response: 'Timings' must be a list for lap {lap_number}"
            )

        for timing in timings:
            if not isinstance(timing, dict):
                raise JolpicaIngestError(
                    f"Malformed Jolpica response: timing entry must be an object on lap {lap_number}"
                )

            driver_id = timing.get("driverId")
            if not isinstance(driver_id, str) or not driver_id.strip():
                raise JolpicaIngestError(
                    f"Malformed Jolpica response: missing 'driverId' on lap {lap_number}"
                )

            raw_time = timing.get("time")
            lap_time = None if raw_time is None else str(raw_time)
            position = _parse_optional_int(timing.get("position"), "Timings[].position")

            record_key = (int(expected_season), int(expected_round), lap_number, driver_id)
            row = {
                "season": int(expected_season),
                "round_number": int(expected_round),
                "event_name": event_name,
                "circuit_id": circuit_id,
                "lap_number": lap_number,
                "driver_id": driver_id,
                "lap_time": lap_time,
                "position": position,
                "session_type": "R",
                "source": "jolpica",
                "ingested_at_utc": ingested_at_utc,
            }
            keyed_rows.append((record_key, row))

    return api_total, event_name, circuit_id, keyed_rows


def fetch_season_calendar(
    season: int,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[JolpicaCalendarRace]:
    """Fetch and parse the race calendar for a championship season from Jolpica."""
    url = build_calendar_url(season)
    payload = _fetch_json(url, timeout=timeout)

    mr_data = payload.get("MRData")
    if not isinstance(mr_data, dict):
        raise JolpicaIngestError("Malformed Jolpica calendar response: missing 'MRData' object")

    race_table = mr_data.get("RaceTable")
    if not isinstance(race_table, dict):
        raise JolpicaIngestError("Malformed Jolpica calendar response: missing 'MRData.RaceTable' object")

    races = race_table.get("Races")
    if not isinstance(races, list) or len(races) == 0:
        raise JolpicaIngestError(
            f"No calendar races returned by Jolpica for season={season}."
        )

    calendar: list[JolpicaCalendarRace] = []
    for race in races:
        if not isinstance(race, dict):
            raise JolpicaIngestError("Malformed Jolpica calendar response: race entry must be an object")

        race_season = _parse_non_negative_int(race.get("season"), "Races[].season")
        round_num = _parse_non_negative_int(race.get("round"), "Races[].round")

        race_name = race.get("raceName")
        if not isinstance(race_name, str) or not race_name.strip():
            raise JolpicaIngestError(
                f"Malformed Jolpica calendar response: missing 'raceName' for round {round_num}"
            )

        circuit = race.get("Circuit")
        if not isinstance(circuit, dict):
            raise JolpicaIngestError(
                f"Malformed Jolpica calendar response: missing 'Circuit' for round {round_num}"
            )
        circuit_id = circuit.get("circuitId")
        if not isinstance(circuit_id, str) or not circuit_id.strip():
            raise JolpicaIngestError(
                f"Malformed Jolpica calendar response: missing 'Circuit.circuitId' for round {round_num}"
            )

        raw_date = race.get("date")
        if not isinstance(raw_date, str) or not raw_date.strip():
            raise JolpicaIngestError(
                f"Malformed Jolpica calendar response: missing 'date' for round {round_num}"
            )
        try:
            race_date = date.fromisoformat(raw_date.strip())
        except ValueError as exc:
            raise JolpicaIngestError(
                f"Malformed Jolpica calendar response: invalid 'date' {raw_date!r} for round {round_num}"
            ) from exc

        calendar.append(
            JolpicaCalendarRace(
                season=race_season,
                round=round_num,
                race_name=race_name,
                circuit_id=circuit_id,
                date=race_date,
            )
        )

    calendar.sort(key=lambda item: item.round)
    return calendar


def fetch_round_laps(
    season: int,
    round_number: int,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch, paginate, flatten, deduplicate, and validate all Jolpica lap timings for a race."""
    ingested_at = _utc_now_iso()
    offset = 0
    pages_fetched = 0
    total_records_retrieved = 0
    expected_total: int | None = None
    event_name: str | None = None
    circuit_id: str | None = None
    records_by_key: dict[tuple[int, int, int, str], dict[str, Any]] = {}

    while True:
        if pages_fetched > 0 and request_delay > 0:
            time.sleep(request_delay)

        payload = fetch_laps_page(
            season,
            round_number,
            offset=offset,
            limit=PAGE_LIMIT,
            timeout=timeout,
        )
        pages_fetched += 1

        page_total, page_event_name, page_circuit_id, keyed_rows = _parse_laps_page(
            payload,
            expected_season=season,
            expected_round=round_number,
            ingested_at_utc=ingested_at,
        )

        if expected_total is None:
            expected_total = page_total
            event_name = page_event_name
            circuit_id = page_circuit_id
        elif page_total != expected_total:
            raise JolpicaIngestError(
                f"Inconsistent MRData.total across pages for season={season} round={round_number}: "
                f"expected {expected_total}, got {page_total} at offset={offset}."
            )

        if not keyed_rows:
            raise JolpicaIngestError(
                f"Page at offset={offset} returned zero timing records for "
                f"season={season} round={round_number} (expected total={expected_total})."
            )

        total_records_retrieved += len(keyed_rows)
        for key, row in keyed_rows:
            if key not in records_by_key:
                records_by_key[key] = row

        offset += PAGE_LIMIT
        if offset >= expected_total:
            break

    unique_records = len(records_by_key)
    if expected_total is None or unique_records != expected_total:
        raise JolpicaIngestError(
            f"Record count validation failed for season={season} round={round_number}: "
            f"API reported total={expected_total}, but collected {unique_records} unique records "
            f"({total_records_retrieved} retrieved across {pages_fetched} pages)."
        )

    df = pd.DataFrame(list(records_by_key.values()), columns=BRONZE_LAPS_COLUMNS)
    summary = {
        "event_name": event_name,
        "circuit_id": circuit_id,
        "pages_fetched": pages_fetched,
        "total_records_retrieved": total_records_retrieved,
        "unique_records": unique_records,
        "api_total": expected_total,
    }
    return df, summary


def ingest_round_laps(
    season: int,
    round_number: int,
    *,
    config: PipelineConfig | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
) -> IngestedJolpicaLapsArtifacts:
    """Ingest all Jolpica lap timings for a season/round and write Bronze Parquet."""
    cfg = config or get_config()
    cfg.ensure_directories()

    df, summary = fetch_round_laps(
        season,
        round_number,
        timeout=timeout,
        request_delay=request_delay,
    )
    out_dir = round_output_dir(cfg.bronze_dir, season, round_number)
    output_path = out_dir / "laps.parquet"
    written = write_bronze_parquet(df, output_path)
    if written is None:
        raise JolpicaIngestError(
            f"Failed to write Bronze Parquet for season={season} round={round_number}."
        )

    return IngestedJolpicaLapsArtifacts(
        season=int(season),
        round_number=int(round_number),
        event_name=str(summary["event_name"]),
        circuit_id=str(summary["circuit_id"]),
        pages_fetched=int(summary["pages_fetched"]),
        total_records_retrieved=int(summary["total_records_retrieved"]),
        unique_records=int(summary["unique_records"]),
        api_total=int(summary["api_total"]),
        output_path=written,
    )


def ingest_season_laps(
    season: int,
    *,
    config: PipelineConfig | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    request_delay: float = DEFAULT_REQUEST_DELAY_SECONDS,
    as_of_date: date | None = None,
    rounds: Sequence[int] | None = None,
    skip_existing: bool = False,
) -> SeasonIngestSummary:
    """Ingest Jolpica lap timings for completed calendar rounds of a season."""
    cfg = config or get_config()
    cfg.ensure_directories()

    calendar = fetch_season_calendar(season, timeout=timeout)
    reference_date = as_of_date or datetime.now(timezone.utc).date()

    completed_races = [race for race in calendar if race.date <= reference_date]
    requested_rounds = set(int(r) for r in rounds) if rounds is not None else None
    if requested_rounds is not None:
        known_rounds = {race.round for race in calendar}
        unknown_rounds = sorted(requested_rounds - known_rounds)
        if unknown_rounds:
            raise JolpicaIngestError(
                f"Requested round(s) {unknown_rounds} not found in season {season} calendar."
            )
        target_races = [race for race in completed_races if race.round in requested_rounds]
    else:
        target_races = completed_races

    attempted_rounds: list[int] = []
    succeeded_rounds: list[IngestedJolpicaLapsArtifacts] = []
    failed_rounds: list[FailedRoundIngest] = []
    skipped_rounds: list[int] = [
        race.round for race in calendar if race.date > reference_date
    ]

    for race in target_races:
        existing_file = round_output_dir(cfg.bronze_dir, season, race.round) / "laps.parquet"
        if skip_existing and existing_file.is_file():
            logger.info(
                "Skipping season=%s round=%s (%s); Bronze file already exists.",
                season,
                race.round,
                race.race_name,
            )
            skipped_rounds.append(race.round)
            continue

        if len(attempted_rounds) > 0 and request_delay > 0:
            time.sleep(request_delay)

        attempted_rounds.append(race.round)
        try:
            artifact = ingest_round_laps(
                season,
                race.round,
                config=cfg,
                timeout=timeout,
                request_delay=request_delay,
            )
            succeeded_rounds.append(artifact)
        except Exception as exc:
            logger.error(
                "Failed Jolpica ingestion for season=%s round=%s (%s): %s",
                season,
                race.round,
                race.race_name,
                exc,
            )
            failed_rounds.append(
                FailedRoundIngest(
                    round_number=race.round,
                    event_name=race.race_name,
                    error=str(exc),
                )
            )

    total_timing_records = sum(item.unique_records for item in succeeded_rounds)
    output_paths = [item.output_path for item in succeeded_rounds]

    return SeasonIngestSummary(
        season=int(season),
        total_calendar_rounds=len(calendar),
        completed_calendar_rounds=len(completed_races),
        attempted_rounds=attempted_rounds,
        succeeded_rounds=succeeded_rounds,
        failed_rounds=failed_rounds,
        skipped_rounds=sorted(skipped_rounds),
        total_timing_records=total_timing_records,
        output_paths=output_paths,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest Jolpica lap timing data into the Bronze layer."
    )
    parser.add_argument("--season", type=int, required=True, help="Championship year (e.g. 2024)")
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--round",
        dest="round_number",
        type=int,
        help="Single championship round number (e.g. 8)",
    )
    target_group.add_argument(
        "--all-rounds",
        action="store_true",
        help="Ingest all completed rounds from the season calendar.",
    )
    target_group.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        help="Specific round numbers to ingest or retry (e.g. --rounds 3 12).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip rounds that already have a Bronze laps.parquet file.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP request timeout in seconds. Default: {DEFAULT_TIMEOUT_SECONDS}.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY_SECONDS,
        help=f"Delay in seconds between API requests. Default: {DEFAULT_REQUEST_DELAY_SECONDS}.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Jolpica Bronze lap ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)

    if args.round_number is not None:
        artifact = ingest_round_laps(
            args.season,
            args.round_number,
            timeout=args.timeout,
            request_delay=args.delay,
        )
        print(f"Season / Round:           {artifact.season} Round {artifact.round_number}")
        print(f"Event Name:               {artifact.event_name}")
        print(f"Pages Fetched:            {artifact.pages_fetched}")
        print(f"Timing Records Retrieved: {artifact.total_records_retrieved}")
        print(f"Unique Records:           {artifact.unique_records}")
        print(f"Output Parquet Path:      {artifact.output_path}")
        return 0

    summary = ingest_season_laps(
        args.season,
        timeout=args.timeout,
        request_delay=args.delay,
        rounds=args.rounds,
        skip_existing=args.skip_existing,
    )
    succeeded_nums = [item.round_number for item in summary.succeeded_rounds]
    print(f"Season:                   {summary.season}")
    print(f"Total Calendar Rounds:    {summary.total_calendar_rounds}")
    print(f"Completed Rounds:         {summary.completed_calendar_rounds}")
    print(f"Succeeded Rounds ({len(succeeded_nums)}):     {succeeded_nums}")
    print(f"Failed Rounds ({len(summary.failed_rounds)}):        {[f.round_number for f in summary.failed_rounds]}")
    print(f"Total Timing Records:     {summary.total_timing_records}")
    print(f"Output Paths ({len(summary.output_paths)}):")
    for path in summary.output_paths:
        print(f"  - {path}")

    if summary.failed_rounds:
        print("Failure Details:")
        for failure in summary.failed_rounds:
            print(f"  - Round {failure.round_number} ({failure.event_name}): {failure.error}")
        failed_args = " ".join(str(f.round_number) for f in summary.failed_rounds)
        print(
            f"Status:                   INCOMPLETE (retry failed rounds with: "
            f"--season {summary.season} --rounds {failed_args})"
        )
        return 1

    if not summary.is_complete_success:
        print("Status:                   INCOMPLETE (no rounds ingested)")
        return 1

    print("Status:                   COMPLETE SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
