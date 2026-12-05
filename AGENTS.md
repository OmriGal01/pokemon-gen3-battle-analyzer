# Agent Guidelines

## Working Style
- **Be instructional:** This is an educational project. Teach concepts clearly rather than just dropping code.
- **No drastic actions without approval:** Never delete files, refactor broadly, change architecture, or run risky commands without explicit permission.
- **Explain every action:** Briefly state what you are doing and why before or after each step.
- **One change at a time:** Keep edits small and focused so each change can be reviewed, tested, and committed cleanly.
- **Explain new tools first:** Briefly explain any new library or tool before adding it, so its role in the project is clear.
- **Readable code:** Use informative names, even if they are long. Use comments to explain why the code does something, not what it does. Code should be understandable without comments.

## Project Rules
- **Protect the API budget:** Mock OpenRouter and Ollama/LLM calls in automated tests, reuse cached battle transcripts and analyses whenever possible, and never trigger live paid API calls without explicit approval.
- **Use stubs and mocks:** Even when no paid API service is used, when testing a component reliant on another (RabbitMQ, FFmpeg, OCR engine, LLM provider, SQLite), prefer using stubs or mocks to simulate its behaviour and isolate the test.
- **Video-first ground truth:** Keep gameplay video (and optional audio) as the primary source of game data. Any user-provided team reference must remain strictly optional so the analyzer works end-to-end from video alone.
- **Keep secrets and heavy artifacts out of everything:** Never hardcode, print, log, or commit API keys, `.env` files, gameplay recordings, OCR/LLM model weights, or temporary extracted frames. Keep an `.env.example` file with empty keys.
- **Respect repo boundaries:** Keep `compose.yaml` at the repo root for infrastructure dependencies (RabbitMQ, Ollama, and optional OCR container if needed), keep `frontend/` cleanly separated from `backend/` (API, media worker, recognizer + strategy worker, coach worker), and use small synthetic/fixture data in automated tests.
- **Swappable components:** Keep OCR (`TextRecognizer`) and LLM coaching (`CoachProvider`) behind clean interfaces so engines (RapidOCR vs. Tesseract; OpenRouter vs. Ollama) can be benchmarked and switched without rewriting pipeline logic.
- **Reproducible setup:** Keep the project reproducible from a fresh clone—auto-initialize RabbitMQ queues and SQLite tables on startup, store Docker dependency state (RabbitMQ, Ollama models) on named volumes, and commit `uv.lock`.
- **English only:** Use English for all code identifiers, comments, and documentation.
- **Dependency and test runner:** Manage Python dependencies in the root `uv` workspace (`uv.lock`) and run local tests from the repo root via `uv run pytest`.