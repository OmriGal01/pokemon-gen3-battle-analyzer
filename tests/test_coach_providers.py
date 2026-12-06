from __future__ import annotations

import json

import httpx
import pytest

from backend.coach_worker.providers import (
    CoachProviderError,
    create_coach_provider,
    verify_and_build_coach_report,
)
from backend.recognizer_worker.strategy import (
    BattleStrategySummary,
    FindingCategory,
    FindingSeverity,
    StrategyFinding,
    StrategyReport,
)
from backend.shared.config import AppSettings
from backend.shared.models import CoachProviderName


def _make_sample_strategy_report() -> StrategyReport:
    return StrategyReport(
        job_id="job-coach-1",
        transcript_hash="hash-abc",
        overall_risk_rating="high",
        party_sources_used={"observed_from_video": ["Marshtomp", "Breloom"], "optional_reference_team": []},
        battles=[
            BattleStrategySummary(
                battle_index=1,
                start_seconds=10.0,
                end_seconds=90.0,
                risk_rating="high",
                player_attacks=5,
                super_effective_attacks=3,
                resisted_or_immune_attacks=1,
                faints_suffered=1,
                close_calls=1,
                findings=[
                    StrategyFinding(
                        battle_index=1,
                        timestamp_seconds=30.0,
                        severity=FindingSeverity.HIGH_RISK,
                        category=FindingCategory.SUBOPTIMAL_MATCHUP,
                        title="Risky matchup: Breloom vs. Torkoal",
                        detail="Breloom faces 2x Fire risk; switch to Marshtomp.",
                        player_species="Breloom",
                        opponent_species="Torkoal",
                    ),
                    StrategyFinding(
                        battle_index=1,
                        timestamp_seconds=51.0,
                        severity=FindingSeverity.HIGH_RISK,
                        category=FindingCategory.CLOSE_CALL,
                        title="Close call: Marshtomp survived at 9.0% HP",
                        detail="Marshtomp dropped into red HP against Torkoal.",
                        player_species="Marshtomp",
                        opponent_species="Torkoal",
                    ),
                ],
            )
        ],
        mvp_species="Marshtomp",
    )


def test_openrouter_provider_sends_auth_header_and_parses_fenced_json() -> None:
    captured_requests: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        llm_json = {
            "summary": "Strong finish from Marshtomp, but leaving Breloom in against Torkoal was costly.",
            "takeaways": [
                {"timestamp_seconds": 30.0, "advice": "Switch Breloom out to Marshtomp immediately against Torkoal."},
                {"timestamp_seconds": 51.0, "advice": "Heal Marshtomp before dropping into single-digit HP."},
            ],
            "next_battle_tip": "Lead with your Water/Ground resist against Fire gyms.",
        }
        body = {"choices": [{"message": {"content": f"```json\n{json.dumps(llm_json)}\n```"}}]}
        return httpx.Response(200, json=body)

    settings = AppSettings(
        _env_file=None,
        openrouter_api_key="sk-or-test-key",
        openrouter_model="google/gemini-2.0-flash-lite-001",
    )
    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    provider = create_coach_provider(CoachProviderName.OPENROUTER, settings, http_client=client)

    coach_report = provider.generate_coaching(_make_sample_strategy_report())

    assert len(captured_requests) == 1
    assert captured_requests[0].headers["Authorization"] == "Bearer sk-or-test-key"
    assert str(captured_requests[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert coach_report.provider == CoachProviderName.OPENROUTER
    assert len(coach_report.takeaways) == 2
    assert coach_report.rejected_takeaways == []


def test_ollama_provider_works_without_api_key() -> None:
    captured_requests: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "summary": "Marshtomp carried the fight.",
                                "takeaways": [
                                    {"timestamp_seconds": 30.5, "advice": "Avoid Fire matchups with Breloom."}
                                ],
                                "next_battle_tip": "Keep Marshtomp healthy.",
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    settings = AppSettings(_env_file=None, ollama_model="qwen2.5:1.5b")
    client = httpx.Client(transport=httpx.MockTransport(mock_handler))
    provider = create_coach_provider(CoachProviderName.OLLAMA, settings, http_client=client)

    coach_report = provider.generate_coaching(_make_sample_strategy_report())

    assert "Authorization" not in captured_requests[0].headers
    assert str(captured_requests[0].url) == "http://localhost:11434/v1/chat/completions"
    sent_payload = json.loads(captured_requests[0].content.decode("utf-8"))
    assert sent_payload["response_format"]["type"] == "json_schema"
    assert coach_report.provider == CoachProviderName.OLLAMA
    assert coach_report.model == "qwen2.5:1.5b"
    assert len(coach_report.takeaways) == 1


def test_verify_coach_timestamps_rejects_fabricated_timestamp_and_keeps_valid_one() -> None:
    report = _make_sample_strategy_report()
    raw_llm = json.dumps(
        {
            "summary": "Mixed battle performance.",
            "takeaways": [
                {"timestamp_seconds": 30.0, "advice": "Switch out Breloom vs Torkoal."},
                {"timestamp_seconds": 420.0, "advice": "Hallucinated moment that never happened."},
            ],
            "next_battle_tip": "Scout Fire types early.",
        }
    )

    coach = verify_and_build_coach_report(
        raw_response_text=raw_llm,
        report=report,
        provider=CoachProviderName.OLLAMA,
        model="qwen2.5:1.5b",
    )

    assert len(coach.takeaways) == 1
    assert coach.takeaways[0].timestamp_seconds == 30.0
    assert len(coach.rejected_takeaways) == 1
    assert coach.rejected_takeaways[0].timestamp_seconds == 420.0
    assert "not supported" in coach.rejected_takeaways[0].reason


def test_create_openrouter_provider_fails_cleanly_when_api_key_missing() -> None:
    settings = AppSettings(_env_file=None, openrouter_api_key=None)

    with pytest.raises(CoachProviderError, match="OPENROUTER_API_KEY"):
        create_coach_provider(CoachProviderName.OPENROUTER, settings)


def test_provider_surfaces_http_error_cleanly() -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"message": "No endpoints found for deprecated-model"}},
        )

    settings = AppSettings(_env_file=None)
    client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    provider = create_coach_provider(CoachProviderName.OLLAMA, settings, http_client=client)

    with pytest.raises(CoachProviderError, match="No endpoints found for deprecated-model"):
        provider.generate_coaching(_make_sample_strategy_report())
