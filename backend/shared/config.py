from __future__ import annotations

from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.shared.models import CoachProviderName, OcrEngineName


class AppSettings(BaseSettings):
    """Centralized configuration shared by the API and all pipeline workers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_workspace_dir: Path = Path("workspace")
    app_sqlite_path: Path = Path("workspace/jobs.db")

    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_media_queue: str = "media_jobs"
    rabbitmq_recognize_queue: str = "recognize_jobs"
    rabbitmq_coach_queue: str = "coach_jobs"

    ocr_engine: OcrEngineName = "tesseract"

    @field_validator("ocr_engine", mode="before")
    @classmethod
    def default_blank_ocr_engine(cls, value: object) -> object:
        # Treat blank env values (e.g., `OCR_ENGINE=` copied from .env.example) as the default.
        if isinstance(value, str) and not value.strip():
            return "tesseract"
        return value

    default_coach_provider: CoachProviderName = CoachProviderName.NONE

    # SecretStr prevents accidental secret exposure in logs, reprs, or error messages.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "mistralai/mistral-small-24b-instruct-2501"

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:1.5b"

    @field_validator("openrouter_model", mode="before")
    @classmethod
    def default_blank_openrouter_model(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return "mistralai/mistral-small-24b-instruct-2501"
        return value

    def get_job_directory(self, job_id: str) -> Path:
        return self.app_workspace_dir / "jobs" / job_id

    def resolve_coach_model(self, provider: CoachProviderName, override: str | None = None) -> str | None:
        if override:
            return override
        if provider == CoachProviderName.OPENROUTER:
            return self.openrouter_model
        if provider == CoachProviderName.OLLAMA:
            return self.ollama_model
        return None
