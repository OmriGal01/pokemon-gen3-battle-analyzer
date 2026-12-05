from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pika
import pytest
from pika.exceptions import AMQPConnectionError

from backend.shared.config import AppSettings
from backend.shared.models import (
    CoachJobMessage,
    CoachProviderName,
    MediaJobMessage,
    RecognizeJobMessage,
)
from backend.shared.queue import (
    RabbitMQClient,
    connect_with_retry,
    declare_pipeline_queues,
    handle_delivery,
)


@dataclass
class FakeChannel:
    declared_queues: list[tuple[str, bool]] = field(default_factory=list)
    published: list[dict[str, Any]] = field(default_factory=list)
    acked_tags: list[int] = field(default_factory=list)
    nacked: list[tuple[int, bool]] = field(default_factory=list)
    prefetch_count: int | None = None

    def queue_declare(self, *, queue: str, durable: bool = False) -> None:
        self.declared_queues.append((queue, durable))

    def basic_publish(
        self,
        *,
        exchange: str,
        routing_key: str,
        body: bytes,
        properties: pika.BasicProperties,
    ) -> None:
        self.published.append(
            {
                "exchange": exchange,
                "routing_key": routing_key,
                "body": body,
                "properties": properties,
            }
        )

    def basic_qos(self, *, prefetch_count: int) -> None:
        self.prefetch_count = prefetch_count

    def basic_ack(self, *, delivery_tag: int) -> None:
        self.acked_tags.append(delivery_tag)

    def basic_nack(self, *, delivery_tag: int, requeue: bool = True) -> None:
        self.nacked.append((delivery_tag, requeue))


@dataclass
class FakeConnection:
    channel_instance: FakeChannel
    is_open: bool = True

    def channel(self) -> FakeChannel:
        return self.channel_instance

    def close(self) -> None:
        self.is_open = False


def test_declare_pipeline_queues_creates_three_durable_queues() -> None:
    settings = AppSettings(_env_file=None)
    channel = FakeChannel()

    names = declare_pipeline_queues(channel, settings)

    assert names == ("media_jobs", "recognize_jobs", "coach_jobs")
    assert channel.declared_queues == [
        ("media_jobs", True),
        ("recognize_jobs", True),
        ("coach_jobs", True),
    ]


def test_connect_with_retry_recovers_after_transient_failures() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []
    expected_connection = FakeConnection(FakeChannel())

    def flaky_factory(_params: pika.URLParameters) -> FakeConnection:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise AMQPConnectionError("broker still starting")
        return expected_connection

    connection = connect_with_retry(
        "amqp://guest:guest@localhost:5672/",
        max_attempts=5,
        retry_delay_seconds=1.5,
        connection_factory=flaky_factory,
        sleep_fn=sleeps.append,
    )

    assert connection is expected_connection
    assert attempts["count"] == 3
    assert sleeps == [1.5, 1.5]


def test_connect_with_retry_raises_after_exhausting_attempts() -> None:
    def always_failing_factory(_params: pika.URLParameters) -> Any:
        raise AMQPConnectionError("broker unreachable")

    with pytest.raises(AMQPConnectionError):
        connect_with_retry(
            "amqp://guest:guest@localhost:5672/",
            max_attempts=2,
            retry_delay_seconds=0.1,
            connection_factory=always_failing_factory,
            sleep_fn=lambda _seconds: None,
        )


def test_rabbitmq_client_publishes_persistent_json_to_all_three_queues() -> None:
    settings = AppSettings(_env_file=None)
    shared_channel = FakeChannel()
    connections_closed: list[bool] = []

    def fake_factory(_params: pika.URLParameters) -> FakeConnection:
        conn = FakeConnection(shared_channel)
        original_close = conn.close

        def tracked_close() -> None:
            original_close()
            connections_closed.append(True)

        conn.close = tracked_close  # type: ignore[method-assign]
        return conn

    client = RabbitMQClient(settings, connection_factory=fake_factory, sleep_fn=lambda _: None)
    client.publish_media_job(MediaJobMessage(job_id="job-1"))
    client.publish_recognize_job(
        RecognizeJobMessage(job_id="job-1", media_manifest_path="workspace/jobs/job-1/manifest.json")
    )
    client.publish_coach_job(
        CoachJobMessage(
            job_id="job-1",
            coach_provider=CoachProviderName.OLLAMA,
            coach_model="qwen2.5:1.5b",
        )
    )

    assert len(shared_channel.published) == 3
    assert [item["routing_key"] for item in shared_channel.published] == [
        "media_jobs",
        "recognize_jobs",
        "coach_jobs",
    ]
    for item in shared_channel.published:
        assert item["properties"].delivery_mode == pika.DeliveryMode.Persistent
        assert item["properties"].content_type == "application/json"

    coach_payload = json.loads(shared_channel.published[2]["body"].decode("utf-8"))
    assert coach_payload["coach_provider"] == "ollama"
    assert coach_payload["coach_model"] == "qwen2.5:1.5b"
    assert len(connections_closed) == 3


def test_handle_delivery_acks_valid_message_after_handler_succeeds() -> None:
    channel = FakeChannel()
    received: list[MediaJobMessage] = []
    body = MediaJobMessage(job_id="job-42").model_dump_json().encode("utf-8")

    ok = handle_delivery(
        channel=channel,
        delivery_tag=7,
        body=body,
        payload_model=MediaJobMessage,
        handler=received.append,
    )

    assert ok is True
    assert received == [MediaJobMessage(job_id="job-42")]
    assert channel.acked_tags == [7]
    assert channel.nacked == []


def test_handle_delivery_drops_malformed_payload_without_requeue() -> None:
    channel = FakeChannel()
    handler_called = False

    def handler(_msg: MediaJobMessage) -> None:
        nonlocal handler_called
        handler_called = True

    ok = handle_delivery(
        channel=channel,
        delivery_tag=9,
        body=b'{"wrong_field": 123}',
        payload_model=MediaJobMessage,
        handler=handler,
    )

    assert ok is False
    assert handler_called is False
    assert channel.acked_tags == []
    assert channel.nacked == [(9, False)]


def test_handle_delivery_nacks_when_handler_raises() -> None:
    channel = FakeChannel()
    body = MediaJobMessage(job_id="job-err").model_dump_json().encode("utf-8")

    def broken_handler(_msg: MediaJobMessage) -> None:
        raise RuntimeError("ffmpeg failed")

    ok = handle_delivery(
        channel=channel,
        delivery_tag=11,
        body=body,
        payload_model=MediaJobMessage,
        handler=broken_handler,
        requeue_on_error=False,
    )

    assert ok is False
    assert channel.acked_tags == []
    assert channel.nacked == [(11, False)]
