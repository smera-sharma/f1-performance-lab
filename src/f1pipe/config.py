"""Central configuration and path management for the F1 Performance Lab pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_SEASONS: tuple[int, ...] = tuple(range(2018, 2026))
DEFAULT_SESSION_TYPES: tuple[str, ...] = ("R", "Q")


@dataclass(frozen=True)
class PipelineConfig:
    """Resolved filesystem paths and V1 pipeline defaults."""

    project_root: Path
    data_dir: Path
    raw_dir: Path
    fastf1_cache_dir: Path
    jolpica_raw_dir: Path
    bronze_dir: Path
    silver_dir: Path
    gold_dir: Path
    duckdb_path: Path
    seasons: tuple[int, ...] = V1_SEASONS
    session_types: tuple[str, ...] = DEFAULT_SESSION_TYPES

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> PipelineConfig:
        """Build configuration anchored at the given root or detected project root."""
        base = Path(root).resolve() if root is not None else PROJECT_ROOT
        data_dir = base / "data"
        raw_dir = data_dir / "raw"
        return cls(
            project_root=base,
            data_dir=data_dir,
            raw_dir=raw_dir,
            fastf1_cache_dir=raw_dir / "fastf1",
            jolpica_raw_dir=raw_dir / "jolpica",
            bronze_dir=data_dir / "bronze",
            silver_dir=data_dir / "silver",
            gold_dir=data_dir / "gold",
            duckdb_path=data_dir / "f1_lab.duckdb",
        )

    def ensure_directories(self) -> None:
        """Create required data directories if they do not already exist."""
        for directory in (
            self.raw_dir,
            self.fastf1_cache_dir,
            self.jolpica_raw_dir,
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_config(root: Path | str | None = None) -> PipelineConfig:
    """Return the pipeline configuration for the project."""
    return PipelineConfig.from_root(root)
