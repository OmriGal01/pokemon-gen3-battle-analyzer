from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

import pika
from pika.exceptions import AMQPConnectionError
from pydantic import BaseModel, ValidationError

from backend.shared.config import AppSettings
from backend.shared.models import (
    CoachJobMessage,
    MediaJobMessage,
    RecognizeJobMessage,
)

logger = logging.getLogger(__name__)

MessageT = TypeVar("MessageT", bound=BaseModel)


class QueuePublisher(Protocol):
    """Minimal publishing interface so API and workers stay decoupled from pika."""

    def publish_media_job(self, message: MediaJobMessage) -> None: ...

    def publish_recognize_job(self, message: RecognizeJobMessage) -> None: ...

    def publish_coach_job(self, message: CoachJobMessage) -> None: ...


def connect_with_retry(
    rabbitmq_url: str,
    *,
    max_attempts: int = 10,
    retry_delay_seconds: float = 2.0,
    connection_factory: Callable[[pika.URLParameters], Any] = pika.BlockingConnection,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Connect to RabbitMQ with retry backoff while the broker finishes starting."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    parameters = pika.URLParameters(rabbitmq_url)
    # Long video downloads or CPU-bound OCR batches can exceed RabbitMQ's 60s default heartbeat.
    parameters.heartbeat = 600
    parameters.blocked_connection_timeout = 300
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return connection_factory(parameters)
        except AMQPConnectionError as exc:
            last_error = exc
            if attempt == max_attempts:
                break
            logger.warning(
                "RabbitMQ connection attempt %s/%s failed; retrying in %.1fs",
                attempt,
                max_attempts,
                retry_delay_seconds,
            )
            sleep_fn(retry_delay_seconds)

    assert last_error is not None
    raise last_error


def declare_pipeline_queues(channel: Any, settings: AppSettings) -> tuple[str, str, str]:
    """Declare all three pipeline queues as durable so jobs survive broker restarts."""
    queue_names = (
        settings.rabbitmq_media_queue,
        settings.rabbitmq_recognize_queue,
        settings.rabbitmq_coach_queue,
    )
    for queue_name in queue_names:
        channel.queue_declare(queue=queue_name, durable=True)
    return queue_names


def handle_delivery(
    *,
    channel: Any,
    delivery_tag: int,
    body: bytes,
    payload_model: type[MessageT],
    handler: Callable[[MessageT], None],
    requeue_on_error: bool = False,
) -> bool:
    """Validate, dispatch, and manually acknowledge or reject a single RabbitMQ delivery."""
    try:
        parsed_message = payload_model.model_validate_json(body)
    except ValidationError:
        # Rejecting malformed payloads without requeue prevents infinite poison-pill loops.
        logger.exception("Discarding invalid message for %s", payload_model.__name__)
        channel.basic_nack(delivery_tag=delivery_tag, requeue=False)
        return False

    try:
        handler(parsed_message)
    except Exception:
        logger.exception("Worker handler failed while processing %s", payload_model.__name__)
        channel.basic_nack(delivery_tag=delivery_tag, requeue=requeue_on_error)
        return False

    channel.basic_ack(delivery_tag=delivery_tag)
    return True


class RabbitMQClient:
    """Thin RabbitMQ client for publishing and consuming pipeline job messages."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        connection_factory: Callable[[pika.URLParameters], Any] = pika.BlockingConnection,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._connection_factory = connection_factory
        self._sleep_fn = sleep_fn

    def _open_channel(self) -> tuple[Any, Any]:
        connection = connect_with_retry(
            self._settings.rabbitmq_url,
            connection_factory=self._connection_factory,
            sleep_fn=self._sleep_fn,
        )
        channel = connection.channel()
        declare_pipeline_queues(channel, self._settings)
        return connection, channel

    def ensure_queues(self) -> tuple[str, str, str]:
        connection, channel = self._open_channel()
        try:
            return (
                self._settings.rabbitmq_media_queue,
                self._settings.rabbitmq_recognize_queue,
                self._settings.rabbitmq_coach_queue,
            )
        finally:
            connection.close()

    def publish_json_message(self, queue_name: str, payload: BaseModel) -> None:
        connection, channel = self._open_channel()
        try:
            channel.basic_publish(
                exchange="",
                routing_key=queue_name,
                body=payload.model_dump_json().encode("utf-8"),
                properties=pika.BasicProperties(
                    delivery_mode=pika.DeliveryMode.Persistent,
                    content_type="application/json",
                ),
            )
        finally:
            connection.close()

    def publish_media_job(self, message: MediaJobMessage) -> None:
        self.publish_json_message(self._settings.rabbitmq_media_queue, message)

    def publish_recognize_job(self, message: RecognizeJobMessage) -> None:
        self.publish_json_message(self._settings.rabbitmq_recognize_queue, message)

    def publish_coach_job(self, message: CoachJobMessage) -> None:
        self.publish_json_message(self._settings.rabbitmq_coach_queue, message)

    def consume_queue(
        self,
        *,
        queue_name: str,
        payload_model: type[MessageT],
        handler: Callable[[MessageT], None],
        requeue_on_error: bool = False,
    ) -> None:
        """Consume messages one at a time (`prefetch_count=1`) until interrupted."""
        connection, channel = self._open_channel()
        try:
            # Restricting prefetch to 1 prevents one busy worker from hoarding queued jobs.
            channel.basic_qos(prefetch_count=1)

            def _on_message(ch: Any, method: Any, _properties: Any, body: bytes) -> None:
                handle_delivery(
                    channel=ch,
                    delivery_tag=method.delivery_tag,
                    body=body,
                    payload_model=payload_model,
                    handler=handler,
                    requeue_on_error=requeue_on_error,
                )

            channel.basic_consume(
                queue=queue_name,
                on_message_callback=_on_message,
                auto_ack=False,
            )
            channel.start_consuming()
        finally:
            if connection.is_open:
                connection.close()
