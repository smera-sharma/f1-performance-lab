"""FastF1 Bronze-layer ingestion module for F1 Performance Lab."""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import fastf1
import pandas as pd
from fastf1.exceptions import DataNotLoadedError

from f1pipe.config import PipelineConfig, get_config

logger = logging.getLogger(__name__)


class MissingSessionDataError(RuntimeError):
    """Raised when essential FastF1 session data (laps or results) is unavailable."""


@dataclass(frozen=True)
class IngestedSessionArtifacts:
    """Summary of Bronze Parquet artifacts written for one FastF1 session."""

    season: int
    round_number: int
    event_name: str
    session_type: str
    output_dir: Path
    files: dict[str, Path]
    row_counts: dict[str, int]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "unknown"


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with mixed/non-scalar object columns converted to strings."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]):
            non_null = cleaned[col].dropna()
            if non_null.empty:
                continue
            has_complex = non_null.map(
                lambda v: not isinstance(v, (str, int, float, bool))
            ).any()
            if has_complex:
                cleaned[col] = cleaned[col].map(
                    lambda v: None if pd.isna(v) else str(v)
                )
    return cleaned


def _add_bronze_lineage(
    df: pd.DataFrame,
    *,
    season: int,
    round_number: int,
    event_name: str,
    session_type: str,
    ingested_at_utc: str,
) -> pd.DataFrame:
    """Attach standard Bronze provenance columns to an extracted DataFrame."""
    enriched = pd.DataFrame(df).reset_index(drop=True).copy()
    enriched["season"] = int(season)
    enriched["round_number"] = int(round_number)
    enriched["event_name"] = str(event_name)
    enriched["session_type"] = str(session_type)
    enriched["source"] = "fastf1"
    enriched["ingested_at_utc"] = ingested_at_utc
    return enriched


def _safe_event_value(event: Any, key: str, default: Any = None) -> Any:
    try:
        value = event[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if pd.isna(value) else value


def _safe_session_attr(session: Any, attr: str) -> Any:
    """Return a FastF1 session attribute, or None when DataNotLoadedError is raised."""
    try:
        return getattr(session, attr, None)
    except DataNotLoadedError:
        return None


def enable_fastf1_cache(cache_dir: Path | str | None = None) -> Path:
    """Ensure the FastF1 cache directory exists and enable FastF1 caching."""
    resolved = Path(cache_dir).resolve() if cache_dir is not None else get_config().fastf1_cache_dir
    resolved.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(resolved))
    return resolved


def fetch_event_schedule(
    season: int,
    *,
    include_testing: bool = False,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Fetch the FastF1 event schedule for a given championship season."""
    enable_fastf1_cache(cache_dir)
    schedule = fastf1.get_event_schedule(season, include_testing=include_testing)
    df = pd.DataFrame(schedule).reset_index(drop=True).copy()
    df["season"] = int(season)
    df["source"] = "fastf1"
    df["ingested_at_utc"] = _utc_now_iso()
    return df


def load_session(
    season: int,
    event: int | str,
    session_type: str = "R",
    *,
    telemetry: bool = False,
    weather: bool = True,
    messages: bool = True,
    cache_dir: Path | str | None = None,
) -> Any:
    """Load a FastF1 session with caching enabled."""
    enable_fastf1_cache(cache_dir)
    session = fastf1.get_session(season, event, session_type)
    session.load(
        laps=True,
        telemetry=telemetry,
        weather=weather,
        messages=messages,
    )
    return session


def extract_session_metadata(
    session: Any,
    season: int,
    session_type: str,
    *,
    ingested_at_utc: str | None = None,
) -> pd.DataFrame:
    """Extract a single-row Bronze metadata DataFrame for a loaded session."""
    event = _safe_session_attr(session, "event") or {}
    round_number = int(_safe_event_value(event, "RoundNumber", 0) or 0)
    event_name = str(_safe_event_value(event, "EventName", "Unknown Event"))
    session_date = _safe_session_attr(session, "date")
    drivers = _safe_session_attr(session, "drivers") or []

    record = {
        "season": int(season),
        "round_number": round_number,
        "event_name": event_name,
        "official_event_name": str(_safe_event_value(event, "OfficialEventName", event_name)),
        "country": _safe_event_value(event, "Country"),
        "location": _safe_event_value(event, "Location"),
        "event_format": _safe_event_value(event, "EventFormat"),
        "event_date": (
            str(_safe_event_value(event, "EventDate"))
            if _safe_event_value(event, "EventDate") is not None
            else None
        ),
        "session_name": _safe_session_attr(session, "name"),
        "session_type": str(session_type),
        "session_date_utc": None if session_date is None or pd.isna(session_date) else str(session_date),
        "total_laps": _safe_session_attr(session, "total_laps"),
        "driver_count": len(drivers),
        "source": "fastf1",
        "ingested_at_utc": ingested_at_utc or _utc_now_iso(),
    }
    return pd.DataFrame([record])


def extract_session_results(
    session: Any,
    season: int,
    session_type: str,
    *,
    ingested_at_utc: str | None = None,
) -> pd.DataFrame:
    """Extract session classification/results with Bronze provenance columns."""
    event = _safe_session_attr(session, "event") or {}
    round_number = int(_safe_event_value(event, "RoundNumber", 0) or 0)
    event_name = str(_safe_event_value(event, "EventName", "Unknown Event"))

    results = _safe_session_attr(session, "results")
    if results is None or len(results.columns) == 0:
        return pd.DataFrame()

    return _add_bronze_lineage(
        results,
        season=season,
        round_number=round_number,
        event_name=event_name,
        session_type=session_type,
        ingested_at_utc=ingested_at_utc or _utc_now_iso(),
    )


def extract_session_laps(
    session: Any,
    season: int,
    session_type: str,
    *,
    ingested_at_utc: str | None = None,
) -> pd.DataFrame:
    """Extract lap-level records with Bronze provenance columns."""
    event = _safe_session_attr(session, "event") or {}
    round_number = int(_safe_event_value(event, "RoundNumber", 0) or 0)
    event_name = str(_safe_event_value(event, "EventName", "Unknown Event"))

    laps = _safe_session_attr(session, "laps")
    if laps is None or len(laps.columns) == 0:
        return pd.DataFrame()

    return _add_bronze_lineage(
        laps,
        season=season,
        round_number=round_number,
        event_name=event_name,
        session_type=session_type,
        ingested_at_utc=ingested_at_utc or _utc_now_iso(),
    )


def extract_session_weather(
    session: Any,
    season: int,
    session_type: str,
    *,
    ingested_at_utc: str | None = None,
) -> pd.DataFrame:
    """Extract session weather samples if loaded, otherwise return an empty DataFrame."""
    event = _safe_session_attr(session, "event") or {}
    round_number = int(_safe_event_value(event, "RoundNumber", 0) or 0)
    event_name = str(_safe_event_value(event, "EventName", "Unknown Event"))

    weather = _safe_session_attr(session, "weather_data")
    if weather is None or len(weather.columns) == 0:
        return pd.DataFrame()

    return _add_bronze_lineage(
        weather,
        season=season,
        round_number=round_number,
        event_name=event_name,
        session_type=session_type,
        ingested_at_utc=ingested_at_utc or _utc_now_iso(),
    )


def write_bronze_parquet(df: pd.DataFrame, output_path: Path | str) -> Path | None:
    """Persist a Bronze DataFrame to Parquet via DuckDB.

    Returns None when the DataFrame has no columns to serialize.
    """
    if df is None or len(df.columns) == 0:
        return None

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    prepared = _sanitize_for_parquet(df)

    con = duckdb.connect(database=":memory:")
    try:
        con.register("bronze_df", prepared)
        escaped_path = target.as_posix().replace("'", "''")
        con.execute(f"COPY bronze_df TO '{escaped_path}' (FORMAT PARQUET)")
    finally:
        con.close()

    return target


def session_output_dir(
    bronze_dir: Path,
    season: int,
    round_number: int,
    event_name: str,
    session_type: str,
) -> Path:
    """Build deterministic Bronze partition path for a FastF1 session."""
    event_slug = _slugify(event_name)
    session_slug = _slugify(session_type)
    return (
        bronze_dir
        / "fastf1"
        / f"season={int(season)}"
        / f"round={int(round_number):02d}_{event_slug}"
        / f"session={session_slug}"
    )


def ingest_session(
    season: int,
    event: int | str,
    session_type: str = "R",
    *,
    config: PipelineConfig | None = None,
    telemetry: bool = False,
    weather: bool = True,
    messages: bool = True,
) -> IngestedSessionArtifacts:
    """Load one FastF1 session and write Bronze Parquet tables to disk."""
    cfg = config or get_config()
    cfg.ensure_directories()

    session = load_session(
        season,
        event,
        session_type,
        telemetry=telemetry,
        weather=weather,
        messages=messages,
        cache_dir=cfg.fastf1_cache_dir,
    )

    ingested_at = _utc_now_iso()
    metadata_df = extract_session_metadata(
        session, season, session_type, ingested_at_utc=ingested_at
    )
    round_number = int(metadata_df.loc[0, "round_number"])
    event_name = str(metadata_df.loc[0, "event_name"])

    out_dir = session_output_dir(
        cfg.bronze_dir, season, round_number, event_name, session_type
    )

    tables: dict[str, pd.DataFrame] = {
        "session_metadata": metadata_df,
        "results": extract_session_results(
            session, season, session_type, ingested_at_utc=ingested_at
        ),
        "laps": extract_session_laps(
            session, season, session_type, ingested_at_utc=ingested_at
        ),
    }
    missing_essential = [
        name for name in ("results", "laps") if tables[name].empty
    ]
    if missing_essential:
        raise MissingSessionDataError(
            f"Essential FastF1 data unavailable for season={season} "
            f"round={round_number} ({event_name}) session={session_type}: "
            f"missing or empty {', '.join(missing_essential)}."
        )

    if weather:
        tables["weather"] = extract_session_weather(
            session, season, session_type, ingested_at_utc=ingested_at
        )

    files: dict[str, Path] = {}
    row_counts: dict[str, int] = {}
    for table_name, df in tables.items():
        row_counts[table_name] = int(len(df))
        written = write_bronze_parquet(df, out_dir / f"{table_name}.parquet")
        if written is not None:
            files[table_name] = written

    return IngestedSessionArtifacts(
        season=int(season),
        round_number=round_number,
        event_name=event_name,
        session_type=str(session_type),
        output_dir=out_dir,
        files=files,
        row_counts=row_counts,
    )


def ingest_season(
    season: int,
    session_types: tuple[str, ...] | None = None,
    *,
    config: PipelineConfig | None = None,
    telemetry: bool = False,
    weather: bool = True,
    messages: bool = True,
    stop_on_error: bool = False,
) -> list[IngestedSessionArtifacts]:
    """Ingest all scheduled championship events for a season into the Bronze layer."""
    cfg = config or get_config()
    cfg.ensure_directories()
    target_sessions = session_types or cfg.session_types

    schedule = fetch_event_schedule(
        season, include_testing=False, cache_dir=cfg.fastf1_cache_dir
    )
    write_bronze_parquet(
        schedule, cfg.bronze_dir / "fastf1" / f"season={int(season)}" / "schedule.parquet"
    )

    artifacts: list[IngestedSessionArtifacts] = []
    for _, event_row in schedule.iterrows():
        round_number = int(event_row["RoundNumber"])
        if round_number <= 0:
            continue
        for session_type in target_sessions:
            try:
                result = ingest_session(
                    season,
                    round_number,
                    session_type,
                    config=cfg,
                    telemetry=telemetry,
                    weather=weather,
                    messages=messages,
                )
                artifacts.append(result)
            except Exception as exc:
                logger.warning(
                    "Failed to ingest season=%s round=%s session=%s: %s",
                    season,
                    round_number,
                    session_type,
                    exc,
                )
                if stop_on_error:
                    raise

    return artifacts


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest FastF1 session data into the Bronze layer."
    )
    parser.add_argument("--season", type=int, required=True, help="Championship year (e.g. 2024)")
    parser.add_argument(
        "--event",
        type=str,
        default=None,
        help="Optional event name or round number. Omit to ingest the full season.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="R",
        help="Session identifier when --event is provided (e.g. R, Q, S). Default: R.",
    )
    parser.add_argument(
        "--no-weather",
        action="store_true",
        help="Skip weather data extraction.",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Also load telemetry data during session load.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for FastF1 Bronze ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)
    weather = not args.no_weather

    if args.event is not None:
        event_arg: int | str = int(args.event) if args.event.isdigit() else args.event
        artifact = ingest_session(
            args.season,
            event_arg,
            args.session,
            telemetry=args.telemetry,
            weather=weather,
        )
        print(
            f"Ingested {artifact.season} Round {artifact.round_number} "
            f"({artifact.event_name} - {artifact.session_type}) -> {artifact.output_dir}"
        )
        print(f"Row counts: {artifact.row_counts}")
    else:
        artifacts = ingest_season(
            args.season,
            telemetry=args.telemetry,
            weather=weather,
        )
        print(f"Ingested {len(artifacts)} sessions for season {args.season}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
