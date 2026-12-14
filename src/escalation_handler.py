"""Owner escalation handler for structured summaries, logging, and hand-off."""

from __future__ import annotations

from src.callback_logger import CallbackLogger
from src.models import (
    AgentTurnResponse,
    CallbackLead,
    EscalationActionType,
    EscalationReason,
    EscalationRecord,
    QueueLeadStatus,
)
from src.queue_manager import CallbackQueueManager
from src.telephony_adapter import TelephonyAdapter

_ACTION_BY_REASON: dict[EscalationReason, EscalationActionType] = {
    EscalationReason.CUSTOMER_REQUESTED_OWNER: EscalationActionType.LIVE_TRANSFER,
    EscalationReason.ORDER_OR_PURCHASE_REQUEST: EscalationActionType.PRIORITY_OWNER_CALLBACK,
    EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION: EscalationActionType.PRIORITY_OWNER_CALLBACK,
    EscalationReason.UNKNOWN_INFORMATION: EscalationActionType.PRIORITY_OWNER_CALLBACK,
    EscalationReason.UNMATCHED_PRODUCT: EscalationActionType.PRIORITY_OWNER_CALLBACK,
}


class OwnerEscalationHandler:
    """Builds concise escalation records, persists logs, updates queue, and notifies adapter."""

    def __init__(
        self,
        logger: CallbackLogger,
        queue_manager: CallbackQueueManager | None = None,
        telephony_adapter: TelephonyAdapter | None = None,
    ) -> None:
        self.logger = logger
        self.queue_manager = queue_manager
        self.telephony_adapter = telephony_adapter

    @staticmethod
    def recommend_action(reason: EscalationReason) -> EscalationActionType:
        """Map an EscalationReason to a recommended owner action."""
        return _ACTION_BY_REASON.get(
            reason, EscalationActionType.PRIORITY_OWNER_CALLBACK
        )

    @staticmethod
    def build_summary(
        lead: CallbackLead,
        reason: EscalationReason,
        last_customer_utterance: str,
        turn_history: list[str] | None = None,
    ) -> str:
        """Build a concise, non-PII summary for the shop owner."""
        history_snippet = ""
        if turn_history:
            history_snippet = f" Recent turns: {' | '.join(turn_history[-3:])}."
        utterance_note = (
            f" Last customer utterance: '{last_customer_utterance}'."
            if last_customer_utterance
            else ""
        )
        return (
            f"Lead {lead.lead_id} ({lead.customer_name}) from campaign '{lead.ad_campaign}' "
            f"inquired about '{lead.product_interest}'. Escalated due to {reason.value}."
            f"{utterance_note}{history_snippet}"
        )

    def handle_escalation(
        self,
        lead: CallbackLead,
        response: AgentTurnResponse,
        last_customer_utterance: str = "",
        turn_history: list[str] | None = None,
        call_id: str | None = None,
    ) -> EscalationRecord:
        """Persist escalation, update lead queue status, and optionally dispatch hand-off."""
        recommended_action = self.recommend_action(response.escalation_reason)
        summary = self.build_summary(
            lead=lead,
            reason=response.escalation_reason,
            last_customer_utterance=last_customer_utterance,
            turn_history=turn_history,
        )

        record = self.logger.log_escalation(
            lead=lead,
            customer_message=last_customer_utterance,
            response=response,
            conversation_summary=summary,
            recommended_action=recommended_action,
        )

        if self.queue_manager is not None and self.queue_manager.get_lead(lead.lead_id):
            self.queue_manager.update_lead_status(
                lead.lead_id, QueueLeadStatus.ESCALATED
            )

        if self.telephony_adapter is not None and call_id is not None:
            self.telephony_adapter.handoff_to_owner(call_id, record)

        return record
