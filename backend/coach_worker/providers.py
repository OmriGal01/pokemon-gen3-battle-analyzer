from __future__ import annotations

import json
import re
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field

from backend.recognizer_worker.strategy import StrategyReport
from backend.shared.config import AppSettings
from backend.shared.models import CoachProviderName

_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
TIMESTAMP_TOLERANCE_SECONDS = 1.5


class CoachProviderError(RuntimeError):
    """Raised when an LLM coaching provider cannot be configured, reached, or parsed."""


class CoachTakeaway(BaseModel):
    timestamp_seconds: float | None = None
    advice: str


class RejectedTakeaway(BaseModel):
    timestamp_seconds: float | None = None
    advice: str
    reason: str


class CoachReport(BaseModel):
    """Structured coaching commentary grounded against observed strategy timestamps."""

    job_id: str
    provider: CoachProviderName
    model: str
    cached: bool = False
    summary: str
    takeaways: list[CoachTakeaway] = Field(default_factory=list)
    rejected_takeaways: list[RejectedTakeaway] = Field(default_factory=list)
    next_battle_tip: str = ""


class CoachProvider(Protocol):
    """Swappable LLM coaching interface for OpenRouter and local Ollama."""

    @property
    def provider_name(self) -> CoachProviderName: ...

    @property
    def model_name(self) -> str: ...

    def generate_coaching(self, report: StrategyReport) -> CoachReport: ...


def build_compact_coach_messages(report: StrategyReport) -> list[dict[str, str]]:
    """Build a small, budget-safe prompt containing only deterministic findings and timestamps."""
    compact_payload = {
        "overall_risk_rating": report.overall_risk_rating,
        "mvp_species": report.mvp_species,
        "party_sources_used": report.party_sources_used,
        "rng_audit": report.rng_audit.model_dump(),
        "battles": [
            {
                "battle_index": battle.battle_index,
                "start_seconds": battle.start_seconds,
                "end_seconds": battle.end_seconds,
                "risk_rating": battle.risk_rating,
                "player_attacks": battle.player_attacks,
                "super_effective_attacks": battle.super_effective_attacks,
                "resisted_or_immune_attacks": battle.resisted_or_immune_attacks,
                "heals_used_by_player": battle.heals_used_by_player,
                "faints_suffered": battle.faints_suffered,
                "close_calls": battle.close_calls,
                "findings": [
                    {
                        "timestamp_seconds": f.timestamp_seconds,
                        "category": f.category.value,
                        "severity": f.severity.value,
                        "title": f.title,
                        "detail": f.detail,
                        "recommended_switch": (
                            f.switch_recommendation.recommended_species
                            if f.switch_recommendation
                            else None
                        ),
                    }
                    for f in battle.findings[:12]
                ],
            }
            for battle in report.battles
        ],
    }

    system_prompt = (
        "You are a concise Pokemon Ruby/Sapphire/Emerald (Generation 3) battle coach. "
        "Review ONLY the structured deterministic battle analysis provided by the user. "
        "Do not invent moves, Pokemon, or timestamps that are not in the input. "
        "Respond strictly as valid JSON with this exact schema: "
        '{"summary": "<2-3 sentence overview>", '
        '"takeaways": [{"timestamp_seconds": <number or null>, "advice": "<specific actionable point>"}], '
        '"next_battle_tip": "<1 sentence recommendation>"}. '
        "Include at most 4 takeaways and only cite timestamps present in the input."
    )
    user_prompt = (
        "Generate concise Gen 3 coaching feedback from this deterministic battle report:\n"
        + json.dumps(compact_payload, separators=(",", ":"))
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_PATTERN.search(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise CoachProviderError("LLM coach response did not contain valid JSON") from exc

    if not isinstance(parsed, dict):
        raise CoachProviderError("LLM coach JSON root must be an object")
    return parsed


def verify_and_build_coach_report(
    *,
    raw_response_text: str,
    report: StrategyReport,
    provider: CoachProviderName,
    model: str,
    timestamp_tolerance_seconds: float = TIMESTAMP_TOLERANCE_SECONDS,
) -> CoachReport:
    """Parse LLM JSON output and filter out takeaways whose timestamps are unsupported."""
    payload = _extract_json_object(raw_response_text)

    valid_timestamps: list[float] = []
    for battle in report.battles:
        valid_timestamps.append(battle.start_seconds)
        valid_timestamps.append(battle.end_seconds)
        for finding in battle.findings:
            valid_timestamps.append(finding.timestamp_seconds)

    kept_takeaways: list[CoachTakeaway] = []
    rejected_takeaways: list[RejectedTakeaway] = []

    raw_takeaways = payload.get("takeaways", [])
    if not isinstance(raw_takeaways, list):
        raw_takeaways = []

    for item in raw_takeaways:
        if not isinstance(item, dict):
            continue
        advice = str(item.get("advice", "")).strip()
        if not advice:
            continue
        raw_ts = item.get("timestamp_seconds")
        if raw_ts is None:
            kept_takeaways.append(CoachTakeaway(timestamp_seconds=None, advice=advice))
            continue

        try:
            cited_ts = float(raw_ts)
        except (TypeError, ValueError):
            rejected_takeaways.append(
                RejectedTakeaway(
                    timestamp_seconds=None,
                    advice=advice,
                    reason=f"Invalid non-numeric timestamp '{raw_ts}'",
                )
            )
            continue

        is_supported = any(
            abs(cited_ts - real_ts) <= timestamp_tolerance_seconds for real_ts in valid_timestamps
        )
        if is_supported:
            kept_takeaways.append(CoachTakeaway(timestamp_seconds=cited_ts, advice=advice))
        else:
            rejected_takeaways.append(
                RejectedTakeaway(
                    timestamp_seconds=cited_ts,
                    advice=advice,
                    reason=f"Timestamp {cited_ts:.1f}s is not supported by observed battle events",
                )
            )

    summary = str(payload.get("summary", "")).strip() or "Coaching summary unavailable."
    next_tip = str(payload.get("next_battle_tip", "")).strip()

    return CoachReport(
        job_id=report.job_id,
        provider=provider,
        model=model,
        cached=False,
        summary=summary,
        takeaways=kept_takeaways,
        rejected_takeaways=rejected_takeaways,
        next_battle_tip=next_tip,
    )


class OpenAICompatibleCoachProvider:
    """Unified chat-completions client for both OpenRouter and local Ollama."""

    def __init__(
        self,
        *,
        provider: CoachProviderName,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 45.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._provider = provider
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client

    @property
    def provider_name(self) -> CoachProviderName:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def generate_coaching(self, report: StrategyReport) -> CoachReport:
        endpoint = f"{self._base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        request_body = {
            "model": self._model,
            "messages": build_compact_coach_messages(report),
            "temperature": 0.2,
            "max_tokens": 450,
        }

        client = self._http_client or httpx.Client(timeout=self._timeout_seconds)
        should_close = self._http_client is None
        try:
            response = client.post(endpoint, headers=headers, json=request_body)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            # Surface the provider's JSON error message without exposing Authorization headers.
            api_detail = ""
            try:
                err_json = exc.response.json()
                if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                    api_detail = str(err_json["error"].get("message", "")).strip()
            except Exception:
                api_detail = exc.response.text.strip()[:200]
            suffix = f" — {api_detail}" if api_detail else ""
            raise CoachProviderError(
                f"{self._provider.value} request failed (HTTP {exc.response.status_code}){suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            # Never include Authorization headers or secrets in surfaced error messages.
            raise CoachProviderError(
                f"{self._provider.value} request failed ({type(exc).__name__}): {exc}"
            ) from exc
        finally:
            if should_close:
                client.close()

        try:
            content = str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise CoachProviderError(
                f"{self._provider.value} returned an unexpected chat completion payload"
            ) from exc

        return verify_and_build_coach_report(
            raw_response_text=content,
            report=report,
            provider=self._provider,
            model=self._model,
        )


def create_coach_provider(
    provider: CoachProviderName,
    settings: AppSettings,
    *,
    model_override: str | None = None,
    http_client: httpx.Client | None = None,
) -> CoachProvider:
    if provider == CoachProviderName.OPENROUTER:
        api_key = (
            settings.openrouter_api_key.get_secret_value().strip()
            if settings.openrouter_api_key is not None
            else ""
        )
        if not api_key:
            raise CoachProviderError(
                "OPENROUTER_API_KEY is not configured; set it in .env or select Ollama / None"
            )
        model = settings.resolve_coach_model(provider, override=model_override)
        assert model is not None
        return OpenAICompatibleCoachProvider(
            provider=provider,
            base_url=settings.openrouter_base_url,
            model=model,
            api_key=api_key,
            http_client=http_client,
        )

    if provider == CoachProviderName.OLLAMA:
        model = settings.resolve_coach_model(provider, override=model_override)
        assert model is not None
        return OpenAICompatibleCoachProvider(
            provider=provider,
            base_url=settings.ollama_base_url,
            model=model,
            api_key=None,
            http_client=http_client,
        )

    raise CoachProviderError(f"Cannot create LLM coach provider for '{provider.value}'")
