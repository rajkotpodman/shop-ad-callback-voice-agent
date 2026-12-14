"""Callback queue management with non-destructive runtime state persistence."""

from __future__ import annotations

import csv
from pathlib import Path

from src.knowledge_loader import load_callback_leads
from src.models import CallbackLead, QueueLeadStatus

_LEAD_FIELDNAMES = [
    "lead_id",
    "customer_name",
    "language_pref",
    "ad_campaign",
    "product_interest",
    "status",
]


class CallbackQueueManager:
    """Manages callback leads without destructively overwriting the source fixture CSV."""

    def __init__(
        self,
        source_leads_path: str | Path,
        state_path: str | Path = "logs/queue_state.csv",
    ) -> None:
        self.source_leads_path = Path(source_leads_path)
        self.state_path = Path(state_path)
        self._leads: list[CallbackLead] = []
        self._initialize_state()

    def _initialize_state(self) -> None:
        """Load runtime queue state, seeding from source CSV if state does not exist yet."""
        if self.state_path.exists():
            self._leads = load_callback_leads(self.state_path)
            self._merge_new_source_leads()
        else:
            self._leads = load_callback_leads(self.source_leads_path)
            self._persist_state()

    def _merge_new_source_leads(self) -> None:
        """Append any newly added leads from source CSV without altering existing rows."""
        if not self.source_leads_path.exists():
            return
        existing_ids = {lead.lead_id for lead in self._leads}
        source_leads = load_callback_leads(self.source_leads_path)
        added = False
        for lead in source_leads:
            if lead.lead_id not in existing_ids:
                self._leads.append(lead)
                existing_ids.add(lead.lead_id)
                added = True
        if added:
            self._persist_state()

    def _persist_state(self) -> None:
        """Atomically write all queue rows to the runtime state CSV."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.state_path.with_suffix(".csv.tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_LEAD_FIELDNAMES)
            writer.writeheader()
            for lead in self._leads:
                writer.writerow(lead.model_dump())
        temp_path.replace(self.state_path)

    def list_leads(self) -> list[CallbackLead]:
        """Return a copy of all leads currently in the queue."""
        return list(self._leads)

    def get_lead(self, lead_id: str) -> CallbackLead | None:
        """Look up a single lead by ID."""
        for lead in self._leads:
            if lead.lead_id == lead_id:
                return lead
        return None

    def get_next_pending_lead(self) -> CallbackLead | None:
        """Select the next actionable lead (pending_callback first, then callback_scheduled)."""
        for target_status in (
            QueueLeadStatus.PENDING_CALLBACK.value,
            QueueLeadStatus.CALLBACK_SCHEDULED.value,
        ):
            for lead in self._leads:
                if lead.status == target_status:
                    return lead
        return None

    def update_lead_status(
        self,
        lead_id: str,
        new_status: QueueLeadStatus | str,
    ) -> CallbackLead:
        """Transition a lead's status and persist the updated queue safely."""
        validated_status = (
            new_status
            if isinstance(new_status, QueueLeadStatus)
            else QueueLeadStatus(new_status)
        )
        for index, lead in enumerate(self._leads):
            if lead.lead_id == lead_id:
                updated = lead.model_copy(update={"status": validated_status.value})
                self._leads[index] = updated
                self._persist_state()
                return updated
        raise KeyError(f"Lead ID not found in queue: {lead_id}")

    def enqueue_lead(self, lead: CallbackLead) -> CallbackLead:
        """Add or update a lead in the runtime queue and persist safely."""
        for index, existing in enumerate(self._leads):
            if existing.lead_id == lead.lead_id:
                self._leads[index] = lead
                self._persist_state()
                return lead
        self._leads.append(lead)
        self._persist_state()
        return lead

    def get_queue_summary(self) -> dict[str, int]:
        """Return lead counts grouped by status plus total."""
        summary: dict[str, int] = {status.value: 0 for status in QueueLeadStatus}
        for lead in self._leads:
            summary[lead.status] = summary.get(lead.status, 0) + 1
        summary["total"] = len(self._leads)
        return summary

    def reset_from_source(self) -> list[CallbackLead]:
        """Reset the runtime queue state from the source fixture CSV."""
        self._leads = load_callback_leads(self.source_leads_path)
        self._persist_state()
        return list(self._leads)
