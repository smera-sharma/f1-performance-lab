
"""Orchestrate the Jolpica Bronze, Silver, and Gold pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from f1pipe.config import PipelineConfig, get_config
from f1pipe.ingest.jolpica_ingest import (
    SeasonIngestSummary,
    ingest_season_laps,
)
from f1pipe.clean.jolpica_silver import clean_round_laps
from f1pipe.gold.jolpica_gold import build_round_driver_summary


@dataclass
class RoundPipelineResult:
    """Track the processing status of one race round."""

    round_number: int
    bronze_status: str
    silver_status: str = "not_started"
    gold_status: str = "not_started"
    silver_path: Path | None = None
    gold_path: Path | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class SeasonPipelineResult:
    """Aggregate pipeline execution results for one season."""

    season: int
    ingestion_summary: SeasonIngestSummary
    round_results: list[RoundPipelineResult] = field(default_factory=list)

    @property
    def successful_rounds(self) -> list[int]:
        """Return rounds successfully processed through Gold."""
        return [
            result.round_number
            for result in self.round_results
            if result.gold_status == "success"
        ]

    @property
    def failed_rounds(self) -> list[int]:
        """Return rounds with at least one processing failure."""
        return [
            result.round_number
            for result in self.round_results
            if result.errors
        ]


def run_season_pipeline(
    season: int,
    *,
    config: PipelineConfig | None = None,
    rounds: Sequence[int] | None = None,
    skip_existing: bool = True,
    timeout: float = 30.0,
    request_delay: float = 1.5,
    max_retries: int = 3,
) -> SeasonPipelineResult:
    """Run the Jolpica Bronze, Silver, and Gold pipeline for one season."""

    cfg = config or get_config()
    cfg.ensure_directories()

    # Stage 1: Bronze ingestion
    ingestion = ingest_season_laps(
        season,
        config=cfg,
        rounds=rounds,
        skip_existing=skip_existing,
        timeout=timeout,
        request_delay=request_delay,
        max_retries=max_retries,
    )

    succeeded = {
        item.round_number for item in ingestion.succeeded_rounds
    }

    available = {
        round_number
        for round_number in ingestion.skipped_rounds
        if (
            cfg.bronze_dir
            / "jolpica"
            / f"season={int(season)}"
            / f"round={round_number:02d}"
            / "laps.parquet"
        ).is_file()
    }

    process_rounds = sorted(succeeded | available)

    result = SeasonPipelineResult(
        season=int(season),
        ingestion_summary=ingestion,
    )

    # Stages 2 and 3: Silver cleaning and Gold analytics
    for round_number in process_rounds:
        round_result = RoundPipelineResult(
            round_number=round_number,
            bronze_status=(
                "success" if round_number in succeeded else "skipped_existing"
            ),
        )

        try:
            round_result.silver_path = clean_round_laps(
                season,
                round_number,
                config=cfg,
            )
            round_result.silver_status = "success"
        except Exception as exc:
            round_result.silver_status = "failed"
            round_result.errors.append(f"Silver: {exc}")
            result.round_results.append(round_result)
            continue

        try:
            round_result.gold_path = build_round_driver_summary(
                season,
                round_number,
                config=cfg,
            )
            round_result.gold_status = "success"
        except Exception as exc:
            round_result.gold_status = "failed"
            round_result.errors.append(f"Gold: {exc}")

        result.round_results.append(round_result)

    return result
