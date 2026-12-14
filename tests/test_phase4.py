"""Phase 4 unit tests for telephony adapter, escalation handler, webhook, and call sim."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from src.agent_brain import CallbackAgentBrain
from src.call_sim import run_simulated_call
from src.callback_logger import CallbackLogger
from src.escalation_handler import OwnerEscalationHandler
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMConfig, LLMProvider
from src.models import (
    AgentTurnResponse,
    CallbackLead,
    CallSessionState,
    EscalationActionType,
    EscalationReason,
    QueueLeadStatus,
)
from src.queue_manager import CallbackQueueManager
from src.stt_provider import STTConfig, STTProvider
from src.telephony_adapter import MockTelephonyAdapter, TelephonyConfig
from src.tts_provider import TTSConfig, TTSProvider
from src.voice_pipeline import VoiceTurnPipeline
from src.webhook_server import WebhookAppContext, create_webhook_server

REPO_ROOT = Path(__file__).resolve().parent.parent
PRODUCTS_PATH = REPO_ROOT / "data" / "sample_products.json"
LEADS_PATH = REPO_ROOT / "data" / "sample_leads.csv"


class Phase4Tests(unittest.TestCase):
    """Verify Phase 4 telephony simulation, escalation handling, and webhook intake."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="phase4_test_"))
        self.knowledge = load_shop_knowledge(PRODUCTS_PATH)
        self.repo = KnowledgeRepository(self.knowledge)
        self.queue_manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=self.temp_dir / "queue_state.csv",
        )
        self.logger = CallbackLogger(log_dir=self.temp_dir / "logs")
        self.telephony = MockTelephonyAdapter(TelephonyConfig(mode="mock"))
        self.brain = CallbackAgentBrain(
            self.repo, llm_provider=LLMProvider(LLMConfig(provider="none"))
        )
        self.voice_pipeline = VoiceTurnPipeline(
            brain=self.brain,
            stt_provider=STTProvider(STTConfig(provider="mock")),
            tts_provider=TTSProvider(TTSConfig(provider="fallback")),
            logger=self.logger,
            audio_out_dir=self.temp_dir / "audio_out",
        )
        self.escalation_handler = OwnerEscalationHandler(
            logger=self.logger,
            queue_manager=self.queue_manager,
            telephony_adapter=self.telephony,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_mock_telephony_adapter_lifecycle_and_handoff(self) -> None:
        lead = self.queue_manager.get_next_pending_lead()
        assert lead is not None

        session = self.telephony.initiate_call(lead)
        self.assertEqual(session.state, CallSessionState.QUEUED)

        self.telephony.transition_state(session.call_id, CallSessionState.RINGING)
        self.telephony.transition_state(session.call_id, CallSessionState.CONNECTED)
        self.telephony.send_event(session.call_id, "dtmf", {"digit": "1"})

        resp = AgentTurnResponse(
            spoken_text="Connecting you to the owner.",
            escalate_to_owner=True,
            escalation_reason=EscalationReason.CUSTOMER_REQUESTED_OWNER,
        )
        record = self.escalation_handler.handle_escalation(
            lead=lead,
            response=resp,
            last_customer_utterance="Let me speak to the owner.",
            call_id=session.call_id,
        )
        updated_session = self.telephony.get_session(session.call_id)
        self.assertEqual(updated_session.state, CallSessionState.ESCALATED)
        self.assertIsNotNone(updated_session.owner_handoff_payload)
        assert updated_session.owner_handoff_payload is not None
        self.assertEqual(
            updated_session.owner_handoff_payload["recommended_action"],
            EscalationActionType.LIVE_TRANSFER.value,
        )
        self.assertEqual(record.recommended_action, EscalationActionType.LIVE_TRANSFER)

    def test_escalation_handler_maps_all_reasons(self) -> None:
        expected = {
            EscalationReason.CUSTOMER_REQUESTED_OWNER: EscalationActionType.LIVE_TRANSFER,
            EscalationReason.ORDER_OR_PURCHASE_REQUEST: EscalationActionType.PRIORITY_OWNER_CALLBACK,
            EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION: EscalationActionType.PRIORITY_OWNER_CALLBACK,
            EscalationReason.UNKNOWN_INFORMATION: EscalationActionType.PRIORITY_OWNER_CALLBACK,
            EscalationReason.UNMATCHED_PRODUCT: EscalationActionType.PRIORITY_OWNER_CALLBACK,
        }
        lead = self.queue_manager.get_next_pending_lead()
        assert lead is not None

        for reason, action in expected.items():
            resp = AgentTurnResponse(
                spoken_text="Escalating to owner.",
                escalate_to_owner=True,
                escalation_reason=reason,
            )
            record = self.escalation_handler.handle_escalation(
                lead=lead,
                response=resp,
                last_customer_utterance=f"Trigger {reason.value}",
            )
            self.assertEqual(record.recommended_action, action)
            self.assertIn(lead.lead_id, record.conversation_summary)

    def test_simulated_call_end_to_end_escalation_flow(self) -> None:
        lead = CallbackLead(
            lead_id="LEAD-SIM-901",
            customer_name="Kiran Test",
            language_pref="en",
            ad_campaign="Instagram-MorningBrew-2026",
            product_interest="AeroPour Precision Electric Kettle",
            status=QueueLeadStatus.PENDING_CALLBACK.value,
        )
        report = run_simulated_call(
            lead=lead,
            customer_utterances=[
                "How fast does it boil water?",
                "I want to place an order now.",
            ],
            queue_manager=self.queue_manager,
            voice_pipeline=self.voice_pipeline,
            escalation_handler=self.escalation_handler,
            telephony=self.telephony,
        )
        self.assertTrue(report.escalated)
        self.assertEqual(report.final_call_state, CallSessionState.ESCALATED)
        self.assertEqual(report.final_lead_status, QueueLeadStatus.ESCALATED)
        self.assertEqual(report.turns_executed, 3)
        self.assertIsNotNone(report.escalation_record)
        assert report.escalation_record is not None
        self.assertEqual(
            report.escalation_record.escalation_reason,
            EscalationReason.ORDER_OR_PURCHASE_REQUEST,
        )
        self.assertEqual(len(report.audio_outputs), 3)

    def test_webhook_server_inbound_ad_lead_and_call_turn(self) -> None:
        ctx = WebhookAppContext(
            queue_manager=self.queue_manager,
            voice_pipeline=self.voice_pipeline,
            escalation_handler=self.escalation_handler,
            telephony_adapter=self.telephony,
        )
        server = create_webhook_server(host="127.0.0.1", port=0, context=ctx)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            enqueue_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/inbound-ad-lead",
                data=json.dumps(
                    {
                        "lead_id": "LEAD-WEB-501",
                        "customer_name": "Tara Webhook",
                        "language_pref": "en",
                        "ad_campaign": "TikTok-DeskSetup-2026",
                        "product_interest": "LuminaDesk Adaptive Task Lamp",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(enqueue_req, timeout=5) as resp:
                self.assertEqual(resp.status, 201)
                enqueue_body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(enqueue_body["status"], "enqueued")

            turn_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/call-turn",
                data=json.dumps(
                    {
                        "lead_id": "LEAD-WEB-501",
                        "utterance": "Can I get a custom bulk discount?",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(turn_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                turn_body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(turn_body["escalated"])
                self.assertEqual(
                    turn_body["escalation_reason"],
                    EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION.value,
                )
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
