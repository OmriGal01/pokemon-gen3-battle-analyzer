# Pokémon Gen 3 Game Analyzer *(Draft Architecture & Plan)*

> **Status:** Working draft. This document captures the planned architecture, tech stack, and milestones during development and will be updated into complete user/developer documentation once the project is finished.

## 1. Overview

- **Game:** Pokémon Ruby / Sapphire / Emerald (Game Boy Advance — Generation 3)
- **Target Audience:** Nuzlocke runners, challenge players, and casual Pokémon players reviewing Gym Leader, Elite Four, or route gameplay recordings.
- **Core Question:** *How well did I handle my battles—where did I take unnecessary risks, stay in bad matchups, miss better switches, or make suboptimal move choices (including Gen 3 Physical/Special mistakes)?*
- **Input:** Local gameplay video files (`.mp4`, `.mkv`, `.webm`) or YouTube URLs, with optional start/end timestamps and an **optional** reference party list. The analyzer operates end-to-end from **video alone** as its primary source of game data.

---

## 2. Architecture (Option B+ — 3-Queue Pipeline)

The frontend and backend are cleanly separated. Infrastructure dependencies (`RabbitMQ`, `Ollama`) run in Docker containers via `compose.yaml`, while the Python API and workers run locally via `uv`. Splitting I/O-heavy media extraction from CPU-heavy OCR and LLM calls prevents download waits from blocking recognition and lets users re-run or switch LLM coaches without re-processing video.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Frontend (frontend/ — Lightweight HTML / CSS / JS)                     │
│  • Upload local video OR submit YouTube URL + optional start/end time   │
│  • Optional reference team input + LLM provider selector                │
│    (Off / OpenRouter / Local Ollama)                                    │
│  • Live job status, embedded video player with clickable timestamps,    │
│    HP timeline, battle breakdown, and multi-recording comparison        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP (JSON / Multipart / Video Stream)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Backend API (FastAPI) + SQLite Job Store                               │
│  • Validates input, creates job_id, saves metadata & local job folder   │
│  • Publishes job to RabbitMQ (`media_jobs`)                             │
│  • Serves job status, battle analysis JSON, debug crops, and video      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                          [RabbitMQ: media_jobs]
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  1. Media Worker (I/O-bound: yt-dlp + FFmpeg + OpenCV)                  │
│  • Downloads/trims video excerpt into `workspace/jobs/<job_id>/`        │
│  • Detects 3:2 GBA viewport (strips black bars / borders)               │
│  • Normalizes frames to canonical 480×320 (exact 2× of native 240×160)  │
│  • Segments timeline into OVERWORLD / MENU / BATTLE intervals           │
│  • Writes media manifest and publishes to `recognize_jobs`              │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                        [RabbitMQ: recognize_jobs]
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. Recognizer + Strategy Worker (CPU-bound: OpenCV + OCR + Gen 3 Rules)│
│  A. Battle Recognizer:                                                  │
│     • Reads Player & Opponent HP bars (Green / Yellow / Red fill %)     │
│     • Debounces scrolling text & attack animations for stable frames    │
│     • Preprocesses text ROIs + runs swappable `TextRecognizer`          │
│       (RapidOCR or Tesseract) + `rapidfuzz` Gen 3 dictionary matching   │
│     • Extracts Observed Party from battles and Party/Switch screens     │
│     • Produces structured JSON Battle Transcript with timestamps        │
│  B. Deterministic Gen 3 Strategy Engine (<50ms, pure Python):           │
│     • Cross-references local Gen 3 Pokédex, Type Chart, and Move Table  │
│     • Grades matchups (type advantage, defensive weakness, level, speed)│
│     • Suggests safer switches using Observed Party (+ optional team)    │
│     • Flags suboptimal moves (resisted hits, STAB, Gen 3 Phys/Spec!)    │
│     • Computes Close Calls (<20% HP), RNG Audit, and Party MVP stats    │
│  • Saves deterministic result (immediately viewable in UI!)             │
│  • If LLM coaching is enabled, publishes to `coach_jobs`                │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                         [RabbitMQ: coach_jobs]
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. Coach Worker (LLM I/O: OpenRouter or Local Ollama)                  │
│  • Unified OpenAI-compatible `CoachProvider` interface                  │
│  • Receives ONLY compact Battle Transcript + Deterministic Flags JSON   │
│  • Caches output by `(transcript_hash, provider, model)`                │
│  • Produces concise coaching takeaways citing verified turn timestamps  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Package & Test Runner** | `uv`, `pytest` | Python dependency management (`uv.lock`) and unit/integration testing |
| **Infrastructure Containers** | Docker Compose (`compose.yaml`) | Runs `RabbitMQ` (with management UI) and `Ollama` (named volumes for state/models; optional Tesseract container if benchmarked winner) |
| **Backend API** | `FastAPI`, `uvicorn`, `SQLite` | REST API, video streaming, and persistent job state |
| **Message Queue** | `RabbitMQ` (`pika` or `aio-pika`) | Durable 3-queue pipeline (`media_jobs` → `recognize_jobs` → `coach_jobs`) |
| **Media Ingestion** | `yt-dlp`, `FFmpeg`, `OpenCV` | Local/URL ingestion, trimming, 3:2 viewport cropping, battle segmentation |
| **Audio (Optional)** | `librosa` | Optional battle-music / Poké Center jingle verification |
| **OCR & Fuzzy Matching** | `RapidOCR` (`rapidocr-onnxruntime`) or `Tesseract` + `rapidfuzz` | Behind a swappable `TextRecognizer` interface; benchmarked on real GBA frames |
| **Strategy Engine** | Pure Python + static Gen 3 JSON data | Deterministic Gen 3 type chart, 386 Pokédex entries, and Gen 3 move table (type-based Physical/Special split) |
| **LLM Coach** | `httpx` (OpenAI-compatible API) | Supports both **OpenRouter** (cheap text model) and **Local Ollama**, plus `Off` mode |
| **Frontend** | Lightweight HTML / CSS / Vanilla JS | Zero-build browser UI served cleanly separate from the backend API |

---

## 4. Planned Repository Structure

```text
game-analyzer/
├── AGENTS.md
├── README.md                  # Draft during build -> finalized upon completion
├── compose.yaml               # Infrastructure containers (RabbitMQ, Ollama)
├── pyproject.toml             # Root uv workspace & dependencies
├── uv.lock
├── .env.example               # Empty API keys & default local service URLs
├── data/
│   └── gen3/                  # Static Gen 3 Pokédex, Type Chart, and Move DB (JSON)
├── backend/
│   ├── shared/                # Config, schemas, SQLite job store, RabbitMQ helpers
│   ├── api/                   # FastAPI routes, upload/URL handling, video streaming
│   ├── media_worker/          # yt-dlp, FFmpeg trim, 3:2 viewport crop, scene segmentation
│   ├── recognizer_worker/     # HP reader, OCR abstraction, turn state machine, Gen 3 rules engine
│   └── coach_worker/          # OpenRouter & Ollama unified client + response cache
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── tests/                     # Isolated unit tests with stubs, mocks, and small fixtures
```

---

## 5. Milestone Roadmap

1. **Milestone 1 — Foundation & Infrastructure**
   - Initialize `uv` project, `.env.example`, `.gitignore` updates (exclude local job media/weights), `compose.yaml` (RabbitMQ + Ollama on named volumes), SQLite job repository, and RabbitMQ queue bootstrap helpers with unit tests.
2. **Milestone 2 — Media Worker**
   - Support local video files and YouTube URLs with optional start/end timestamps.
   - Implement 3:2 GBA viewport detection/cropping to `480×320` and Overworld/Menu/Battle scene segmentation.
3. **Milestone 3 — Battle Recognizer & OCR Benchmark**
   - Implement HP bar pixel-fill detection (Green/Yellow/Red) and frame-stability debouncing.
   - Build `TextRecognizer` interface with drop-shadow preprocessing + `rapidfuzz` Gen 3 correction; benchmark **RapidOCR vs. Tesseract** on real GBA frames to choose the winner with data.
   - Output structured timestamped Battle Transcript JSON (plus Observed Party detection).
4. **Milestone 4 — Deterministic Gen 3 Strategy Engine**
   - Bundle Gen 3 Pokédex, Type Chart, and Move Table (with Gen 3 type-based Physical/Special split).
   - Implement matchup grading, better-switch recommendations (Observed Party + optional reference team), move critique, close-call detection, RNG audit, and party MVP box score.
5. **Milestone 5 — Coach Worker (OpenRouter + Ollama)**
   - Implement unified `CoachProvider` supporting OpenRouter, local Ollama, and disabled mode, with strict timestamp grounding and local caching.
6. **Milestone 6 — Backend API & Lightweight Browser UI**
   - Build FastAPI endpoints + standalone HTML/CSS/JS frontend with upload/URL form, optional timestamps/team, LLM provider selector, live progress, embedded HTML5 video player with clickable timestamps, HP chart, and recording comparison view.
7. **Milestone 7 — Multi-Recording Verification & Optional Challenge**
   - Run end-to-end on **at least two separate Pokémon Gen 3 recordings** and verify timestamps visually.
   - Define a quantitative metric and build an **Optional Challenge** improvement (e.g., handling custom YouTube streamer overlays/bezels or measuring raw OCR vs. drop-shadow + Gen 3 dictionary correction on held-out battle clips).
   - Finalize `README.md` with exact setup, launch commands, and supported inputs.
