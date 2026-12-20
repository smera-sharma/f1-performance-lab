# F1 Performance Lab

A historical Formula 1 data engineering and data science project aimed at building a validated multi-layer F1 historical database and computing teammate-adjusted driver performance ratings.

---

## 1. Project Overview & Objectives

F1 Performance Lab (`f1pipe`) is structured as a reproducible Medallion (Bronze / Silver / Gold) analytics pipeline backed by Parquet storage and DuckDB:

- **Primary objective:** Build a validated historical Formula 1 dataset across modern and historical seasons, ensuring strict data integrity across pagination, deduplication, and cross-source schema checks.
- **Analytical objective:** Engineer clean session, race, and lap-level datasets to model teammate-adjusted driver ratings and race-pace analytics.

---

## 2. Architecture & Bronze / Silver / Gold Roadmap

```text
  Jolpica API (Primary) ──┐
                          ├──► [ Bronze Layer ] ──► [ Silver Layer ] ──► [ Gold Layer ] ──► Streamlit App
  FastF1 (Enrichment)  ───┘     Parquet (Raw)        Cleaned & Matched    DuckDB / Ratings    (Planned V1)
                                (Implemented)           (Planned)            (Planned)
```

| Layer / Component | Purpose | Status |
| --- | --- | --- |
| **Bronze (`src/f1pipe/ingest/`)** | Raw source ingestion with provenance columns (`source`, `ingested_at_utc`) written to partitioned Parquet via DuckDB | **Implemented** (Jolpica laps & calendar, FastF1 optional enrichment) |
| **Silver (`src/f1pipe/clean/`, `match/`, `validate/`)** | Type normalization (e.g., lap time parsing), entity resolution across sources, and data quality checks | **Planned (V1)** — package placeholders only |
| **Gold (`src/f1pipe/model/`, `data/f1_lab.duckdb`)** | Curated analytical tables in DuckDB and statistical driver rating models | **Planned (V1 / V2)** — package placeholders only |
| **Dashboard (`app/`)** | Interactive Streamlit exploration and diagnostics UI | **Planned (V1)** — directory placeholder only |

---

## 3. Data Sources

- **Jolpica API (Primary Source):** Used as the primary source for historical race calendars and race lap timings (`https://api.jolpi.ca/ergast/f1/`). Chosen for reliable historical coverage and consistent lap-by-lap timing records.
- **FastF1 (Optional Enrichment Source):** Used for optional session-level enrichment (session metadata, classification/results, lap timing details, and weather samples) where upstream timing data is available.

---

## 4. Current Implementation Status

Currently implemented in V1:

- **Central Configuration ([`src/f1pipe/config.py`](src/f1pipe/config.py)):**
  - `PipelineConfig` and `get_config()` managing paths for `data/raw/fastf1`, `data/raw/jolpica`, `data/bronze`, `data/silver`, `data/gold`, and `data/f1_lab.duckdb`.
  - Default V1 season range `2018–2025` (`V1_SEASONS`) and default session types `("R", "Q")`.
- **Jolpica Race-Lap & Season Ingestion ([`src/f1pipe/ingest/jolpica_ingest.py`](src/f1pipe/ingest/jolpica_ingest.py)):**
  - Fetches season calendars (`https://api.jolpi.ca/ergast/f1/{season}.json`) and filters to completed rounds (`race.date <= as_of_date`).
  - Fetches lap timings (`https://api.jolpi.ca/ergast/f1/{season}/{round}/laps.json?limit=100&offset={offset}`) using Python's standard library (`urllib.request`, `json`) with configurable timeouts (`30.0s` default) and polite inter-request delays (`0.25s` default).
  - Handles driver-timing pagination (`limit=100`), including laps split across multiple pages, flattening every `Laps[].Timings[]` record.
  - Deduplicates across pages using the stable record key `(season, round_number, lap_number, driver_id)` and preserves raw `lap_time` strings without fabricating missing values.
  - Validates `MRData.total` consistency, non-empty responses, and `unique_records == MRData.total` before writing Parquet; raises `JolpicaIngestError` on HTTP, timeout, parsing, or count-mismatch failures.
  - Tracks per-season progress (`SeasonIngestSummary`), refuses to report a season as completely successful if any round fails, and supports retrying specific rounds (`--rounds`) or skipping already-ingested rounds (`--skip-existing`).
  - Writes Bronze Parquet via DuckDB to `data/bronze/jolpica/season={season}/round={round_number:02d}/laps.parquet`.
- **FastF1 Enrichment Ingestion ([`src/f1pipe/ingest/fastf1_ingest.py`](src/f1pipe/ingest/fastf1_ingest.py)):**
  - Configures FastF1 local caching under `data/raw/fastf1`.
  - Extracts session metadata, results, laps, and optional weather tables with Bronze lineage columns (`season`, `round_number`, `event_name`, `session_type`, `source`, `ingested_at_utc`).
  - Safely handles `DataNotLoadedError` for unloaded properties (such as `total_laps` or optional `weather_data`) and raises `MissingSessionDataError` if essential `results` or `laps` datasets are unavailable before writing to `data/bronze/fastf1/`.
- **Automated Unit Tests ([`tests/`](tests/)):**
  - 26 mocked offline `unittest` cases across [`tests/test_fastf1_ingest.py`](tests/test_fastf1_ingest.py) (11 tests) and [`tests/test_jolpica_ingest.py`](tests/test_jolpica_ingest.py) (15 tests).

---

## 5. Project Structure

```text
f1-performance-lab/
├── app/                              # Streamlit application (planned for V1)
├── backend/                          # Legacy initial scaffolding & Python 3.12 venv (.venv)
│   ├── main.py
│   ├── requirements.txt
│   └── test_fastf1.py
├── data/
│   ├── raw/
│   │   ├── fastf1/                   # FastF1 cache directory (git-ignored)
│   │   └── jolpica/                  # Raw Jolpica staging directory (git-ignored)
│   ├── bronze/                       # Raw ingested Parquet partitions (git-ignored)
│   ├── silver/                       # Cleaned & matched datasets (planned, git-ignored)
│   ├── gold/                         # Analytical outputs (planned, git-ignored)
│   └── processed/                    # Legacy processed folder placeholder
├── docs/                             # Project documentation (planned)
├── frontend/                         # Legacy placeholder directory
├── notebooks/                        # Exploratory notebooks placeholder
├── src/
│   └── f1pipe/
│       ├── __init__.py
│       ├── config.py                 # Pipeline paths and V1 defaults
│       ├── ingest/
│       │   ├── __init__.py
│       │   ├── fastf1_ingest.py      # Optional FastF1 Bronze ingestion
│       │   └── jolpica_ingest.py     # Primary Jolpica Bronze ingestion
│       ├── clean/                    # Bronze -> Silver cleaning (planned)
│       ├── match/                    # Cross-source entity resolution (planned)
│       ├── validate/                 # Schema & quality checks (planned)
│       └── model/                    # Driver rating models (planned)
├── tests/
│   ├── test_fastf1_ingest.py         # Mocked FastF1 ingestion & config tests
│   └── test_jolpica_ingest.py        # Mocked Jolpica ingestion & pagination tests
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## 6. Environment Setup

### Prerequisites

- **Python `>= 3.12`** (defined in [`pyproject.toml`](pyproject.toml); project virtual environment currently uses Python `3.12.10`).
- Dependencies are pinned in the root [`requirements.txt`](requirements.txt) (`fastf1==3.8.3`, `pandas==2.3.3`, `numpy==2.5.3`, `scikit-learn==1.9.0`, `fastapi==0.141.1`, `uvicorn==0.52.4`, `shap==0.52.0`, `matplotlib==3.11.1`, `duckdb==2.0.1`, `plotly==7.2.0`, `streamlit==1.68.0`).

### Using the Existing Virtual Environment

The existing Python 3.12 virtual environment is located at `backend/.venv`.

- **Windows (PowerShell):**
  ```powershell
  backend\.venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  backend\.venv\Scripts\activate.bat
  ```

### Creating a Fresh Environment (If Setting Up on a New Machine)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: `pyproject.toml` configures `pythonpath = ["src"]` and `testpaths = ["tests"]`. When running `python -m ...` directly from the repository root without an editable install, set `PYTHONPATH=src`.)*

---

## 7. Running Tests

All current unit tests use Python's standard library `unittest` with mocked responses (no live network requests or API calls are made):

```powershell
$env:PYTHONPATH = "src"
backend\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 8. Running Data Ingestion

### Jolpica (Primary Race-Lap Ingestion)

- **Ingest a single race** (e.g., 2024 Round 8 — Monaco Grand Prix):
  ```powershell
  $env:PYTHONPATH = "src"
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.jolpica_ingest --season 2024 --round 8
  ```

- **Ingest all completed rounds for a season** (e.g., 2024):
  ```powershell
  $env:PYTHONPATH = "src"
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.jolpica_ingest --season 2024 --all-rounds
  ```

- **Retry specific rounds or skip already-ingested rounds:**
  ```powershell
  $env:PYTHONPATH = "src"
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.jolpica_ingest --season 2024 --rounds 3 12
  # Or skip rounds that already have Bronze laps.parquet:
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.jolpica_ingest --season 2024 --all-rounds --skip-existing
  ```

- **Optional Jolpica flags:** `--timeout <seconds>` (default `30.0`) and `--delay <seconds>` (default `0.25`).

### FastF1 (Optional Session Enrichment)

- **Ingest a single session** (e.g., 2024 Monaco Race):
  ```powershell
  $env:PYTHONPATH = "src"
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.fastf1_ingest --season 2024 --event Monaco --session R
  ```

- **Ingest a full season** (defaults to `R` and `Q` sessions from `PipelineConfig`):
  ```powershell
  $env:PYTHONPATH = "src"
  backend\.venv\Scripts\python.exe -m f1pipe.ingest.fastf1_ingest --season 2024
  ```

- **Optional FastF1 flags:** `--no-weather`, `--telemetry`.

---

## 9. Roadmap Milestones

- **V1 (In Progress):** Historical data pipeline (`2018–2025`), Bronze/Silver/Gold Parquet & DuckDB storage, automated data validation, and a Streamlit analytics dashboard.
- **V2 (Planned):** Statistical teammate-adjusted driver performance ratings.
- **V3 (Planned):** Pre-2018 historical expansion, advanced cross-source entity resolution, and pipeline monitoring.

---

## 10. Git Exclusions

Generated pipeline outputs, raw API/FastF1 caches, local DuckDB/SQLite databases, and virtual environments are excluded from version control via [`.gitignore`](.gitignore), including:

- `data/raw/*`, `data/bronze/*`, `data/silver/*`, `data/gold/*`, `data/processed/*`
- `*.parquet`, `*.duckdb`, `*.db`, `*.sqlite`, `*.sqlite3`, `*.ff1pkl`
- `backend/.venv/`, `.venv/`, and local secrets (`.env`, `.streamlit/secrets.toml`)
