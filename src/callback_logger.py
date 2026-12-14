"""Structured JSONL logging for conversation turns and owner escalations."""

from __future__ import annotations

from pathlib import Path

from src.models import (
    AgentTurnResponse,
    CallbackLead,
    CallbackLogEntry,
    EscalationActionType,
    EscalationRecord,
    QueueLeadStatus,
)


class CallbackLogger:
    """Appends structured turn and escalation records to JSONL files in log_dir."""

    def __init__(
        self,
        log_dir: str | Path = "logs",
        owner_contact_placeholder: str = "Shop Owner (Placeholder)",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.conversations_path = self.log_dir / "conversations.jsonl"
        self.escalations_path = self.log_dir / "escalations.jsonl"
        self.owner_contact_placeholder = owner_contact_placeholder

    def log_turn(
        self,
        lead: CallbackLead,
        turn_type: str,
        customer_message: str,
        response: AgentTurnResponse,
        audio_in_path: str | None = None,
        audio_out_path: str | None = None,
        latency_ms: float | None = None,
    ) -> CallbackLogEntry:
        """Append a single conversational turn to conversations.jsonl."""
        entry = CallbackLogEntry(
            lead_id=lead.lead_id,
            customer_name=lead.customer_name,
            ad_campaign=lead.ad_campaign,
            turn_type=turn_type,
            customer_message=customer_message,
            agent_spoken_text=response.spoken_text,
            matched_product_id=response.matched_product_id,
            grounded_sources=response.grounded_sources,
            escalate_to_owner=response.escalate_to_owner,
            escalation_reason=response.escalation_reason,
            used_llm=response.used_llm,
            audio_in_path=audio_in_path,
            audio_out_path=audio_out_path,
            latency_ms=latency_ms,
        )
        with self.conversations_path.open("a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")
        return entry

    def log_escalation(
        self,
        lead: CallbackLead,
        customer_message: str,
        response: AgentTurnResponse,
        conversation_summary: str = "",
        recommended_action: EscalationActionType = EscalationActionType.PRIORITY_OWNER_CALLBACK,
    ) -> EscalationRecord:
        """Append an owner escalation / callback record to escalations.jsonl."""
        record = EscalationRecord(
            lead_id=lead.lead_id,
            customer_name=lead.customer_name,
            ad_campaign=lead.ad_campaign,
            product_interest=lead.product_interest,
            matched_product_id=response.matched_product_id,
            escalation_reason=response.escalation_reason,
            customer_message=customer_message,
            conversation_summary=conversation_summary,
            recommended_action=recommended_action,
            owner_contact_placeholder=self.owner_contact_placeholder,
            status=QueueLeadStatus.ESCALATED,
        )
        with self.escalations_path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")
        return record

    def read_conversations(self, limit: int = 50) -> list[CallbackLogEntry]:
        """Read recent conversation log entries from conversations.jsonl."""
        if not self.conversations_path.exists():
            return []
        with self.conversations_path.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        entries = [CallbackLogEntry.model_validate_json(line) for line in lines[-limit:]]
        return entries

    def read_escalations(self, limit: int = 20) -> list[EscalationRecord]:
        """Read recent escalation records from escalations.jsonl."""
        if not self.escalations_path.exists():
            return []
        with self.escalations_path.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        records = [EscalationRecord.model_validate_json(line) for line in lines[-limit:]]
        return records
