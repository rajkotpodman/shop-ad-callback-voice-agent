"""Phase 2 unit tests for queue management, LLM fallback, grounding, and logging."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from src.agent_brain import CallbackAgentBrain, passes_grounding_post_check
from src.callback_logger import CallbackLogger
from src.knowledge_loader import KnowledgeRepository, load_shop_knowledge
from src.llm_provider import LLMConfig, LLMGenerationResult, LLMProvider
from src.models import EscalationReason, QueueLeadStatus
from src.queue_manager import CallbackQueueManager

REPO_ROOT = Path(__file__).resolve().parent.parent
PRODUCTS_PATH = REPO_ROOT / "data" / "sample_products.json"
LEADS_PATH = REPO_ROOT / "data" / "sample_leads.csv"


class _HallucinatingMockLLMProvider(LLMProvider):
    """Test double that simulates an LLM inventing an unverified price/stock claim."""

    def __init__(self) -> None:
        super().__init__(LLMConfig(provider="openai_compatible", api_key="test-key"))

    def is_external_enabled(self) -> bool:
        return True

    def generate_grounded_reply(
        self,
        lead,
        shop_profile,
        product,
        customer_message,
        fallback_text,
    ) -> LLMGenerationResult:
        return LLMGenerationResult(
            text="It costs $99 and is in stock right now!",
            used_llm=True,
            provider_name="mock_llm",
        )


class Phase2Tests(unittest.TestCase):
    """Verify Phase 2 queue, logging, LLM fallback, and strict grounding."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="phase2_test_"))
        self.knowledge = load_shop_knowledge(PRODUCTS_PATH)
        self.repo = KnowledgeRepository(self.knowledge)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_queue_selection_and_non_destructive_status_updates(self) -> None:
        original_csv_bytes = LEADS_PATH.read_bytes()
        state_csv = self.temp_dir / "queue_state.csv"

        manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=state_csv,
        )
        self.assertEqual(len(manager.list_leads()), 4)

        first_lead = manager.get_next_pending_lead()
        self.assertIsNotNone(first_lead)
        assert first_lead is not None
        self.assertEqual(first_lead.lead_id, "LEAD-101")

        updated = manager.update_lead_status("LEAD-101", QueueLeadStatus.COMPLETED)
        self.assertEqual(updated.status, QueueLeadStatus.COMPLETED.value)

        reloaded_manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=state_csv,
        )
        self.assertEqual(len(reloaded_manager.list_leads()), 4)
        next_lead = reloaded_manager.get_next_pending_lead()
        self.assertIsNotNone(next_lead)
        assert next_lead is not None
        self.assertEqual(next_lead.lead_id, "LEAD-102")

        summary = reloaded_manager.get_queue_summary()
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["pending_callback"], 3)
        self.assertEqual(summary["total"], 4)
        self.assertEqual(LEADS_PATH.read_bytes(), original_csv_bytes)

    def test_llm_fallback_without_api_key(self) -> None:
        provider = LLMProvider(LLMConfig(provider="openai_compatible", api_key=""))
        self.assertFalse(provider.is_external_enabled())

        brain = CallbackAgentBrain(self.repo, llm_provider=provider)
        manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=self.temp_dir / "queue_state.csv",
        )
        lead = manager.get_next_pending_lead()
        assert lead is not None

        opening, product = brain.build_opening_greeting(lead)
        self.assertFalse(opening.escalate_to_owner)
        self.assertIsNotNone(product)

        response, _ = brain.handle_customer_turn(
            lead=lead,
            customer_message="What are the customer benefits?",
            active_product=product,
        )
        self.assertFalse(response.used_llm)
        self.assertFalse(response.escalate_to_owner)
        self.assertIn("Customer benefits:", response.spoken_text)
        self.assertIn("prod-kettle-01.customer_benefits", response.grounded_sources)

    def test_post_check_blocks_ungrounded_llm_claims(self) -> None:
        product = self.repo.find_product_by_name("AeroPour Precision Electric Kettle")
        self.assertIsNotNone(product)
        self.assertFalse(
            passes_grounding_post_check(
                "It costs $99 and is in stock!",
                self.knowledge.shop_profile,
                product,
            )
        )

        brain = CallbackAgentBrain(
            self.repo, llm_provider=_HallucinatingMockLLMProvider()
        )
        manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=self.temp_dir / "queue_state.csv",
        )
        lead = manager.get_next_pending_lead()
        assert lead is not None

        response, _ = brain.handle_customer_turn(
            lead=lead,
            customer_message="How fast does it boil water?",
            active_product=product,
        )
        self.assertFalse(response.used_llm)
        self.assertNotIn("$99", response.spoken_text)
        self.assertIn("1200W", response.spoken_text)

    def test_escalation_and_jsonl_logging(self) -> None:
        log_dir = self.temp_dir / "logs"
        logger = CallbackLogger(log_dir=log_dir)
        brain = CallbackAgentBrain(
            self.repo, llm_provider=LLMProvider(LLMConfig(provider="none"))
        )
        manager = CallbackQueueManager(
            source_leads_path=LEADS_PATH,
            state_path=self.temp_dir / "queue_state.csv",
        )
        lead = manager.get_next_pending_lead()
        assert lead is not None

        opening, product = brain.build_opening_greeting(lead)
        logger.log_turn(lead, "opening_greeting", "", opening)

        escalation_turn, _ = brain.handle_customer_turn(
            lead=lead,
            customer_message="Can I speak to the shop owner about a bulk discount?",
            active_product=product,
        )
        self.assertTrue(escalation_turn.escalate_to_owner)
        self.assertEqual(
            escalation_turn.escalation_reason,
            EscalationReason.CUSTOMER_REQUESTED_OWNER,
        )

        logger.log_turn(
            lead,
            "customer_turn",
            "Can I speak to the shop owner about a bulk discount?",
            escalation_turn,
        )
        logger.log_escalation(
            lead,
            "Can I speak to the shop owner about a bulk discount?",
            escalation_turn,
        )

        conversations = logger.read_conversations()
        escalations = logger.read_escalations()
        self.assertEqual(len(conversations), 2)
        self.assertEqual(len(escalations), 1)
        self.assertEqual(escalations[0].lead_id, "LEAD-101")
        self.assertEqual(
            escalations[0].escalation_reason,
            EscalationReason.CUSTOMER_REQUESTED_OWNER,
        )


if __name__ == "__main__":
    unittest.main()
