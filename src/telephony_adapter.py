"""Pluggable telephony adapter with safe MockTelephonyAdapter default."""

from __future__ import annotations

import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from src.models import CallbackLead, CallSessionState, EscalationRecord

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency guard
    httpx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class TelephonyConfig:
    """Configuration for telephony mode and optional webhook endpoints."""

    mode: str = "mock"
    call_webhook_url: str = ""
    escalation_webhook_url: str = ""
    owner_target_placeholder: str = "OWNER_CALLBACK_TARGET_PLACEHOLDER"

    @classmethod
    def from_env(cls) -> "TelephonyConfig":
        """Load telephony configuration from environment variables."""
        return cls(
            mode=os.getenv("TELEPHONY_MODE", "mock").strip().lower(),
            call_webhook_url=os.getenv("CALL_WEBHOOK_URL", "").strip(),
            escalation_webhook_url=os.getenv("ESCALATION_WEBHOOK_URL", "").strip(),
            owner_target_placeholder=os.getenv(
                "OWNER_CALLBACK_TARGET_PLACEHOLDER",
                "OWNER_CALLBACK_TARGET_PLACEHOLDER",
            ).strip(),
        )


class CallSession(BaseModel):
    """Represents a simulated or adapter-backed call session."""

    call_id: str
    lead_id: str
    state: CallSessionState = CallSessionState.QUEUED
    state_history: list[str] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    owner_handoff_payload: dict[str, Any] | None = None


class TelephonyAdapter(ABC):
    """Abstract base interface for call lifecycle and owner hand-off."""

    @abstractmethod
    def initiate_call(self, lead: CallbackLead) -> CallSession:
        """Start an outbound callback session for a lead."""

    @abstractmethod
    def transition_state(
        self,
        call_id: str,
        new_state: CallSessionState,
        detail: str = "",
    ) -> CallSession:
        """Transition a call session to a new lifecycle state."""

    @abstractmethod
    def send_event(
        self,
        call_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Record a DTMF, speech, or turn event on an active call."""

    @abstractmethod
    def handoff_to_owner(
        self,
        call_id: str,
        escalation: EscalationRecord,
    ) -> dict[str, Any]:
        """Trigger owner transfer or callback hand-off for an escalated call."""


class MockTelephonyAdapter(TelephonyAdapter):
    """Safe local telephony simulator that never places real external calls."""

    def __init__(self, config: TelephonyConfig | None = None) -> None:
        self.config = config or TelephonyConfig.from_env()
        self._sessions: dict[str, CallSession] = {}

    def get_session(self, call_id: str) -> CallSession:
        """Retrieve a call session by ID."""
        if call_id not in self._sessions:
            raise KeyError(f"Unknown call_id: {call_id}")
        return self._sessions[call_id]

    def initiate_call(self, lead: CallbackLead) -> CallSession:
        call_id = f"CALL-{lead.lead_id}-{uuid.uuid4().hex[:6]}"
        session = CallSession(
            call_id=call_id,
            lead_id=lead.lead_id,
            state=CallSessionState.QUEUED,
            state_history=[CallSessionState.QUEUED.value],
        )
        self._sessions[call_id] = session
        return session

    def transition_state(
        self,
        call_id: str,
        new_state: CallSessionState,
        detail: str = "",
    ) -> CallSession:
        session = self.get_session(call_id)
        session.state = new_state
        session.state_history.append(new_state.value)
        if detail:
            session.events.append({"event_type": "state_note", "detail": detail})
        return session

    def send_event(
        self,
        call_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        session = self.get_session(call_id)
        event = {"event_type": event_type, "payload": payload}
        session.events.append(event)
        return {"status": "recorded_mock", "call_id": call_id, "event": event}

    def handoff_to_owner(
        self,
        call_id: str,
        escalation: EscalationRecord,
    ) -> dict[str, Any]:
        session = self.get_session(call_id)
        handoff_payload = {
            "call_id": call_id,
            "lead_id": escalation.lead_id,
            "target": self.config.owner_target_placeholder,
            "recommended_action": escalation.recommended_action.value,
            "reason": escalation.escalation_reason.value,
            "summary": escalation.conversation_summary,
            "dispatched_mode": "mock",
        }
        session.owner_handoff_payload = handoff_payload
        self.transition_state(
            call_id,
            CallSessionState.ESCALATED,
            detail=f"Owner handoff ({escalation.recommended_action.value})",
        )
        return handoff_payload


class WebhookTelephonyAdapter(MockTelephonyAdapter):
    """Optional webhook-backed adapter that safely falls back to mock mode."""

    def _post_json(self, url: str, payload: dict[str, Any]) -> bool:
        if self.config.mode != "webhook" or not url or httpx is None:
            return False
        try:
            response = httpx.post(url, json=payload, timeout=5.0)
            response.raise_for_status()
            return True
        except Exception:  # noqa: BLE001 - safe fallback to mock
            return False

    def transition_state(
        self,
        call_id: str,
        new_state: CallSessionState,
        detail: str = "",
    ) -> CallSession:
        session = super().transition_state(call_id, new_state, detail=detail)
        self._post_json(
            self.config.call_webhook_url,
            {
                "call_id": call_id,
                "lead_id": session.lead_id,
                "state": new_state.value,
                "detail": detail,
            },
        )
        return session

    def handoff_to_owner(
        self,
        call_id: str,
        escalation: EscalationRecord,
    ) -> dict[str, Any]:
        payload = super().handoff_to_owner(call_id, escalation)
        delivered = self._post_json(self.config.escalation_webhook_url, payload)
        payload["dispatched_mode"] = "webhook" if delivered else "mock_fallback"
        return payload


def create_telephony_adapter(config: TelephonyConfig | None = None) -> TelephonyAdapter:
    """Factory returning WebhookTelephonyAdapter when configured, else MockTelephonyAdapter."""
    cfg = config or TelephonyConfig.from_env()
    if cfg.mode == "webhook":
        return WebhookTelephonyAdapter(cfg)
    return MockTelephonyAdapter(cfg)
