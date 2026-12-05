# Pokémon Gen 3 Game Analyzer

A **video-only** gameplay analyzer for **Pokémon Ruby, Sapphire, and Emerald (Game Boy Advance — Generation 3)** that inspects recorded battles directly from screen visuals, grades tactical decisions using an authentic Generation 3 rules engine, and optionally generates timestamp-grounded coaching commentary.

- **Target Audience:** Nuzlocke runners, challenge players, and casual Pokémon players reviewing Gym Leader, Elite Four, or route gameplay recordings.
- **Core Question:** *How well did I handle my battles—where did I take unnecessary risks, stay in bad matchups, miss better switches, or make suboptimal move choices (including Gen 3 Physical/Special mistakes)?*
- **Video-First Ground Truth:** Gameplay video is the **only** required source of game data. The analyzer discovers your team, opponents, HP trajectories, moves, faints, and pacing directly from video frames. An optional reference team can be supplied for supplementary switch ideas, but the pipeline works end-to-end from video alone.

---

## Architecture

The system is split into **7 containerized services** orchestrated by `compose.yaml` and decoupled across **3 durable RabbitMQ queues** (`media_jobs` → `recognize_jobs` → `coach_jobs`):

```mermaid
flowchart TD
    User["Player / Reviewer Browser"] --> FE["Frontend (nginx:alpine · :5173)\nUpload / URL · Replay · HP Chart · Compare"]
    FE -- "HTTP JSON / Multipart / Video Stream" --> API["Backend API (FastAPI · :8000)"]
    API <--> DB[("SQLite WAL\njobs + coach_cache")]
    API <--> VOL[("Shared Named Volume\nworkspace_data")]

    API -- "Publish job_id" --> Q1[("RabbitMQ Queue\nmedia_jobs")]
    Q1 --> MW["1. Media Worker\nyt-dlp · FFmpeg · OpenCV"]
    MW -- "Crop 3:2 GBA (480x320) & Menu-Aware Segmentation" --> VOL
    MW -- "Update stage + manifest" --> DB
    MW -- "Publish job_id" --> Q2[("RabbitMQ Queue\nrecognize_jobs")]

    Q2 --> RW["2. Recognizer + Strategy Worker\nOpenCV · Tesseract / RapidOCR · rapidfuzz"]
    KB[("Static Gen 3 Data (data/gen3/)\n386 Pokemon · 354 Moves · 17-Type Chart")] -.-> RW
    RW -- "HP Bars + Transcript + Strategy Report" --> VOL
    RW -- "Save deterministic results (viewable immediately)" --> DB
    RW -- "If LLM Coach enabled" --> Q3[("RabbitMQ Queue\ncoach_jobs")]

    Q3 --> CW["3. Coach Worker\nUnified OpenAI-Compatible Client"]
    CW <--> DB
    CW -. "Cloud (Optional)" .-> OR["OpenRouter API\nmistral-small-24b-instruct-2501"]
    CW -. "Local Container (Optional)" .-> OL["Ollama (:11434)\nqwen2.5:1.5b"]
    CW -- "Timestamp-Verified Commentary" --> VOL
```

---

## Why This Design Works (Key Strengths)

### 1. Mostly Deterministic & Fully Auditable
Rather than sending raw gameplay frames to an expensive vision-language model and hoping it avoids hallucinations, **almost the entire pipeline is deterministic**:
- **Deterministic core:** 3:2 viewport cropping, menu-aware scene segmentation, shake- and occlusion-tolerant HP bar reading, Gen 3 dialogue state machine, type-effectiveness & Physical/Special split grading, switch scoring, close-call detection, RNG audit, MVP box score, and strict LLM timestamp verification.
- **Only two non-deterministic / ML-assisted edges:**
  1. **OCR (`Tesseract` default, `RapidOCR` swappable):** Statistical/neural text recognition on GBA pixel fonts, stabilized with drop-shadow removal, typewriter debouncing, and `rapidfuzz` matching against the Gen 3 vocabulary.
  2. **Optional LLM Coach (`Off` by default, or `Ollama` / `OpenRouter`):** Produces concise coaching takeaways from the compact deterministic JSON summary only. Every cited timestamp is checked against the real battle transcript—fabricated timestamps are automatically filtered out and reported transparently in the UI.

### 2. Queue-Driven Decoupling & Containerization
Separating the stack into independent Docker containers joined by **durable RabbitMQ queues** delivers clear operational benefits:
- **Workload isolation:** Slow network I/O (`yt-dlp` downloads and FFmpeg trimming in `media_worker`) never blocks CPU-bound frame recognition (`recognizer_worker`), and external LLM latency or errors (`coach_worker`) never block or discard the deterministic battle report.
- **Zero-reprocessing coach switching:** Because `media_manifest.json`, `transcript.json`, and `strategy.json` persist on the `workspace_data` volume, users can switch between `None`, `Local Ollama`, and `OpenRouter` (or try a different model) via `POST /api/jobs/{job_id}/coach` without re-downloading or re-OCR'ing the video.
- **Fault tolerance & persistence:** Queues are durable with persistent delivery and manual ack/nack, SQLite runs in WAL mode, and state (`workspace_data`, `rabbitmq_data`, `ollama_models`) lives on Docker named volumes so completed jobs survive container restarts.

### 3. Additional Technical Highlights
- **Complete, authentic Gen 3 knowledge base (`data/gen3/`):** Externalized JSON data covering all **386 Gen 3 Pokémon** (`Bulbasaur` #1 → `Deoxys` #386), all **354 Gen 3 moves** (`Pound` #1 → `Psycho Boost` #354), and the **17-type Gen 3 chart**—built with authentic Gen 3 historical types, base stats, move powers, type-based Physical/Special split, and `dynamic_type` guards for `Weather Ball` and `Hidden Power`.
- **Real-footage visual robustness:**
  - *Temporal viewport detection:* Strips both black pillarboxes/letterboxes and static YouTube overlays/white bezels using pixel-range variance (`max - min`), normalizing every clip to canonical `480×320` (exact 2× of native `240×160` GBA resolution).
  - *Menu-aware battle bridging:* Detects Gen 3 Bag screens, Ruby/Sapphire & Emerald Party menus, and GBA fade-to-black transitions so opening the Bag/Party mid-battle stays one continuous battle while genuine overworld walking still splits separate battles.
  - *Shake- & occlusion-tolerant HP reader:* Tracks vertical hit-shake (`±8 px`), ignores `YES/NO` white popup occlusions and battle-start slide-ins, and applies 2-pass timeline smoothing without erasing real red-HP close calls or faints.
- **Swappable providers & benchmarked OCR:** Both `TextRecognizer` and `CoachProvider` sit behind clean interfaces. On real Pokémon Emerald footage (Flannery Gym Battle), **`Tesseract (--psm 6)` ran 5.2× faster than `RapidOCR`** (`13.6s` vs. `71.0s`) while improving event recall (`29` vs. `25` events, catching missed moves and final KO).
- **Evidence-linked verification UI:** Every strategy finding, HP timeline point, and LLM takeaway jumps the embedded HTML5 video player to that exact timestamp and displays the cropped `480×320` GBA evidence frame.
- **Budget-safe test suite:** **79 automated tests** (unit + full 3-worker end-to-end integration test) using mocks/stubs with zero paid API calls.

---

## Tech Stack

| Layer | Technologies | Role |
| :--- | :--- | :--- |
| **Containerization** | Docker, Docker Compose (`compose.yaml`) | One-command startup for all 7 services with named volumes & healthchecks |
| **Message Broker** | RabbitMQ 3.13 (`pika`) | 3 durable queues (`media_jobs`, `recognize_jobs`, `coach_jobs`) |
| **Backend API & Store** | Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite (WAL) | REST API, video streaming, evidence frame serving, job & LLM cache store |
| **Media Processing** | `yt-dlp`, `FFmpeg` / `ffprobe`, OpenCV, NumPy | Local/YouTube ingestion, timestamp trimming, 3:2 viewport crop, scene segmentation |
| **OCR & Matching** | Tesseract (default), RapidOCR (`rapidocr-onnxruntime`), `rapidfuzz` | Swappable `TextRecognizer` + drop-shadow preprocessing + Gen 3 dictionary correction |
| **Strategy Engine** | Pure Python + `data/gen3/*.json` | Deterministic Gen 3 Pokédex (386), Moves (354), Type Chart (17), UI ROIs, dialogue & strategy rules |
| **LLM Coaching** | `httpx` (OpenAI-compatible), OpenRouter, Local Ollama | Optional narrative coaching with SQLite caching and deterministic timestamp grounding |
| **Frontend** | Vanilla HTML5, CSS3, JavaScript (`nginx:alpine`) | Zero-build browser UI with replay player, interactive `<canvas>` HP chart, and side-by-side comparison |
| **Tooling & Tests** | `uv` (`uv.lock`), `pytest` | Locked dependency management and isolated automated testing |

---

## Installation & Quick Start

### Prerequisites
- **Docker** with Docker Compose (required to run the full stack).
- **`uv`** (optional, only needed if you want to run `pytest` locally on the host).

### 1. Configure Environment (Optional)
The analyzer works out of the box with **zero API keys** in deterministic mode (`DEFAULT_COACH_PROVIDER=none`).

If you want to enable cloud LLM coaching via OpenRouter or customize defaults, copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

Key environment variables (see [.env.example](.env.example)):
- `OCR_ENGINE=` — Leave blank for default (`tesseract`), or set `rapidocr`.
- `DEFAULT_COACH_PROVIDER=none` — Default LLM coach (`none`, `ollama`, or `openrouter`).
- `OPENROUTER_API_KEY=` — Optional OpenRouter key for cloud coaching.
- `OPENROUTER_MODEL=` — Leave blank for default (`mistralai/mistral-small-24b-instruct-2501`).
- `OLLAMA_MODEL=qwen2.5:1.5b` — Model used when selecting Local Ollama.

### 2. Launch the Full Stack
From the repository root, start all 7 containers with a single command:

```bash
docker compose up --build -d
```

Check that all services are running:

```bash
docker compose ps
```

### 3. Access the Services
- **Web UI:** http://localhost:5173
- **Backend API & Interactive Docs (Swagger):** http://localhost:8000/docs
- **RabbitMQ Management UI:** http://localhost:15672 (`guest` / `guest`)

### 4. Optional: Pull a Local Ollama Model
If you want free, fully offline LLM coaching inside the `ollama` container:

```bash
docker compose exec ollama ollama pull qwen2.5:1.5b
```

---

## Usage

### Accepted Video Inputs
You can feed gameplay video into the analyzer in two ways:
1. **Local Video File Upload:** `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`
2. **Online Video Link:** Any `http://` or `https://` video URL supported by `yt-dlp` (e.g., YouTube URLs such as `https://www.youtube.com/watch?v=...`).

For both local files and links, you can optionally specify:
- **Start Time / End Time** (`MM:SS`, `HH:MM:SS`, or seconds) to extract a specific Gym or battle excerpt.
- **LLM Coach Provider** (`None`, `Local Ollama`, or `OpenRouter`) and optional custom model override.
- **Optional Reference Team** (comma-separated species names) if you want supplementary switch recommendations for bench Pokémon that never appeared on screen.

### Using the Web UI (`http://localhost:5173`)
1. Choose **Upload Video** or **YouTube URL**, enter a recording title, select a file or paste a URL, and optionally fill in start/end timestamps.
2. Click **Queue Analysis**. The sidebar tracks live job progress (`queued_media` → `processing_media` → `queued_recognize` → `recognizing` → `queued_coach` → `coaching` → `finished`).
3. Click a completed recording to inspect:
   - **KPI Strip:** Detected GBA viewport aspect check, number of battles, Super-Effective hit rate, Red-HP close calls, faints, and Party MVP.
   - **Timestamped Strategy Findings & Replay Player:** Click any `▶ MM:SS` button to jump the embedded video player to that moment and view the cropped `480×320` GBA evidence frame.
   - **Interactive Battle HP Timeline:** Switch between battles in multi-battle recordings and click anywhere on the HP graph to seek the video.
   - **Party MVP Box Score, RNG Audit & Scene Pacing:** Per-Pokémon moves/effectiveness/min HP, crits/misses/statuses, and time spent in battle/menus/overworld.
   - **LLM Coach Panel:** Run or switch between `Local Ollama` and `OpenRouter` on any finished job (cached automatically in SQLite).
   - **Compare Two Recordings:** Select any two analyzed recordings in the sidebar for a side-by-side metrics table.

### Key REST API Endpoints (`http://localhost:8000`)

| Method & Path | Description |
| :--- | :--- |
| `GET /api/health` | Health check (`{"status": "ok"}`) |
| `GET /api/config` | Active OCR engine, default coach models, supported video extensions (never exposes keys) |
| `POST /api/jobs/upload` | Multipart local video upload (`file`, `title`, optional `start_seconds`, `end_seconds`, `coach_provider`, `optional_reference_team_json`) |
| `POST /api/jobs/url` | Submit YouTube/HTTP URL job (`title`, `url`, optional `start_seconds`, `end_seconds`, `coach_provider`, `optional_reference_team`) |
| `GET /api/jobs` | List all submitted jobs with risk rating, MVP, and battle count |
| `GET /api/jobs/{job_id}` | Full job details (media summary, battle transcript, deterministic strategy report, and LLM coach report) |
| `POST /api/jobs/{job_id}/coach` | Re-run or switch LLM coach provider/model on an existing job without re-processing video |
| `GET /api/jobs/{job_id}/video` | Stream the ingested clip for HTML5 replay |
| `GET /api/jobs/{job_id}/frames/{filename}` | Serve cropped `480×320` evidence frame PNGs (with path-traversal protection) |

---

## Running Automated Tests

All tests run locally with mocked/stubbed external dependencies (zero live API calls or downloads):

```bash
uv sync --frozen
uv run pytest -v
```

---

## Repository Structure

```text
game-analyzer/
├── compose.yaml                  # Full 7-service Docker Compose stack
├── Dockerfile.backend            # Python 3.12 + FFmpeg + Tesseract + uv runtime
├── pyproject.toml                # Workspace dependencies & pytest config
├── uv.lock                       # Locked dependency tree for reproducible installs
├── .env.example                  # Template configuration with empty API keys
├── data/
│   └── gen3/
│       ├── pokedex.json          # All 386 Gen 3 Pokémon (authentic Gen 3 types & base stats)
│       ├── moves.json            # All 354 Gen 3 moves (historical values + dynamic_type tags)
│       ├── type_chart.json       # Authentic Gen 3 17-type chart & Physical/Special split
│       ├── ui_layout.json        # Canonical 480x320 GBA HUD, dialogue, and menu ROIs
│       ├── dialogue_rules.json   # Gen 3 battle dialogue patterns, items, and status regexes
│       └── strategy_rules.json   # Tunable risk thresholds and MVP scoring weights
├── backend/
│   ├── shared/                   # Settings, Pydantic models, SQLite WAL store, RabbitMQ client
│   ├── api/                      # FastAPI application, upload/URL routes, media & frame serving
│   ├── media_worker/             # yt-dlp/FFmpeg ingestion, temporal 3:2 crop, menu-aware segmentation
│   ├── recognizer_worker/        # HP reader, OCR engines, transcript builder, Gen 3 strategy engine
│   └── coach_worker/             # OpenRouter/Ollama client, timestamp grounding, SQLite cache
├── frontend/
│   ├── Dockerfile                # nginx:alpine static web server
│   ├── index.html                # Single-page analyzer UI
│   ├── styles.css                # Dark theme styling
│   └── app.js                    # API integration, HTML5 replay, HP canvas chart, comparison view
└── tests/                        # 79 unit & 3-worker pipeline integration tests (zero paid calls)
```

---

## Stopping & Cleaning Up

Stop containers while keeping saved jobs, RabbitMQ queues, and pulled Ollama models on named volumes:

```bash
docker compose down
```

To also remove all persistent Docker volumes:

```bash
docker compose down -v
```
