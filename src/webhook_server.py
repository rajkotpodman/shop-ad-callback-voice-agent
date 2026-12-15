"""Lightweight stdlib HTTP webhook server for inbound ad leads and call turns."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.agent_brain import CallbackAgentBrain
from src.callback_logger import CallbackLogger
from src.escalation_handler import OwnerEscalationHandler
from src.knowledge_loader import (
    KnowledgeRepository,
    load_shop_knowledge,
    resolve_products_path,
)
from src.llm_provider import LLMProvider
from src.models import CallbackLead, InboundAdLeadRequest
from src.queue_manager import CallbackQueueManager
from src.stt_provider import STTProvider
from src.telephony_adapter import TelephonyAdapter, create_telephony_adapter
from src.tts_provider import TTSProvider
from src.voice_pipeline import VoiceTurnPipeline


@dataclass
class WebhookAppContext:
    """Shared application dependencies for webhook request handlers."""

    queue_manager: CallbackQueueManager
    voice_pipeline: VoiceTurnPipeline
    escalation_handler: OwnerEscalationHandler
    telephony_adapter: TelephonyAdapter


def build_default_context(
    products_path: str | Path = "data/sample_products.json",
    leads_path: str | Path = "data/sample_leads.csv",
    queue_state_path: str | Path = "logs/queue_state.csv",
    log_dir: str | Path = "logs",
    audio_out_dir: str | Path = "audio_out",
) -> WebhookAppContext:
    """Construct a WebhookAppContext from configured paths and environment."""
    knowledge = load_shop_knowledge(products_path)
    queue_manager = CallbackQueueManager(leads_path, state_path=queue_state_path)
    logger = CallbackLogger(log_dir=log_dir)
    brain = CallbackAgentBrain(
        KnowledgeRepository(knowledge),
        llm_provider=LLMProvider(),
    )
    voice_pipeline = VoiceTurnPipeline(
        brain=brain,
        stt_provider=STTProvider(),
        tts_provider=TTSProvider(),
        logger=logger,
        audio_out_dir=audio_out_dir,
    )
    telephony_adapter = create_telephony_adapter()
    escalation_handler = OwnerEscalationHandler(
        logger=logger,
        queue_manager=queue_manager,
        telephony_adapter=telephony_adapter,
    )
    return WebhookAppContext(
        queue_manager=queue_manager,
        voice_pipeline=voice_pipeline,
        escalation_handler=escalation_handler,
        telephony_adapter=telephony_adapter,
    )


def _make_handler(context: WebhookAppContext) -> type[BaseHTTPRequestHandler]:
    class CallbackWebhookHandler(BaseHTTPRequestHandler):
        """Handles inbound ad-lead enqueue and simulated call-turn requests."""

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep test/CLI output clean

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"}
                )
                return

            if self.path == "/inbound-ad-lead":
                try:
                    req = InboundAdLeadRequest.model_validate(body)
                    lead = CallbackLead.model_validate(req.model_dump())
                    enqueued = context.queue_manager.enqueue_lead(lead)
                    self._send_json(
                        HTTPStatus.CREATED,
                        {
                            "status": "enqueued",
                            "lead": enqueued.model_dump(),
                            "queue_summary": context.queue_manager.get_queue_summary(),
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)}
                    )
                return

            if self.path == "/call-turn":
                lead_id = str(body.get("lead_id", "")).strip()
                utterance = str(body.get("utterance", "")).strip()
                call_id = body.get("call_id")
                lead = context.queue_manager.get_lead(lead_id)
                if lead is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"Lead not found: {lead_id}"},
                    )
                    return

                turn_result, _ = context.voice_pipeline.process_voice_turn(
                    lead=lead,
                    simulated_utterance=utterance,
                    auto_log_escalation=False,
                )
                escalation_record = None
                if turn_result.agent_response.escalate_to_owner:
                    escalation_record = (
                        context.escalation_handler.handle_escalation(
                            lead=lead,
                            response=turn_result.agent_response,
                            last_customer_utterance=utterance,
                            call_id=call_id,
                        )
                    )

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "lead_id": lead_id,
                        "transcript": turn_result.transcript,
                        "agent_reply": turn_result.agent_response.spoken_text,
                        "escalated": turn_result.agent_response.escalate_to_owner,
                        "escalation_reason": (
                            turn_result.agent_response.escalation_reason.value
                        ),
                        "escalation_record": (
                            escalation_record.model_dump()
                            if escalation_record is not None
                            else None
                        ),
                        "audio_out_path": turn_result.tts_result.audio_path,
                        "latency_ms": turn_result.total_latency_ms,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return CallbackWebhookHandler


def create_webhook_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    context: WebhookAppContext | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port."""
    app_ctx = context or build_default_context()
    handler_cls = _make_handler(app_ctx)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    """Start the local webhook intake server from environment configuration."""
    load_dotenv()
    host = os.getenv("WEBHOOK_HOST", "127.0.0.1")
    port = int(os.getenv("WEBHOOK_PORT", "8080"))
    server = create_webhook_server(
        host=host,
        port=port,
        context=build_default_context(
            products_path=resolve_products_path(),
            leads_path=os.getenv("SHOP_LEADS_PATH", "data/sample_leads.csv"),
            queue_state_path=os.getenv("QUEUE_STATE_PATH", "logs/queue_state.csv"),
            log_dir=os.getenv("LOG_DIR", "logs"),
            audio_out_dir=os.getenv("AUDIO_OUT_DIR", "audio_out"),
        ),
    )
    print(f"Listening on http://{host}:{port} (POST /inbound-ad-lead, POST /call-turn)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down webhook server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
