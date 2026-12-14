"""Typed Pydantic models for the shop ad-callback voice agent."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pydantic import BaseModel, Field


class QueueLeadStatus(str, Enum):
    """Lifecycle statuses for an inbound ad-inquiry callback lead."""

    PENDING_CALLBACK = "pending_callback"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    CALLBACK_SCHEDULED = "callback_scheduled"


class EscalationReason(str, Enum):
    """Structured reasons for escalating a call to the shop owner."""

    NONE = "none"
    UNKNOWN_INFORMATION = "unknown_information"
    CUSTOM_PRICING_OR_NEGOTIATION = "custom_pricing_or_negotiation"
    ORDER_OR_PURCHASE_REQUEST = "order_or_purchase_request"
    CUSTOMER_REQUESTED_OWNER = "customer_requested_owner"
    UNMATCHED_PRODUCT = "unmatched_product"


class ShopProfile(BaseModel):
    """Core shop metadata and policies loaded from the knowledge base."""

    shop_id: str = Field(..., min_length=1)
    shop_name: str = Field(..., min_length=1)
    tagline: str = Field(..., min_length=1)
    owner_name: str = Field(..., min_length=1)
    business_hours: str = Field(..., min_length=1)
    warranty_policy: str = Field(..., min_length=1)
    delivery_policy: str = Field(..., min_length=1)


class ProductFAQ(BaseModel):
    """A single grounded FAQ entry for a product."""

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)


class Product(BaseModel):
    """A shop product with strictly grounded features, benefits, and FAQs."""

    product_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    key_features: list[str] = Field(default_factory=list)
    customer_benefits: list[str] = Field(default_factory=list)
    faqs: list[ProductFAQ] = Field(default_factory=list)


class ShopKnowledgeBase(BaseModel):
    """Validated container for the shop profile and product catalog."""

    shop_profile: ShopProfile
    products: list[Product] = Field(default_factory=list)


class CallbackLead(BaseModel):
    """Synthetic/sanitized inbound ad-inquiry callback lead record."""

    lead_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    language_pref: str = Field(default="en", min_length=2)
    ad_campaign: str = Field(..., min_length=1)
    product_interest: str = Field(..., min_length=1)
    status: str = Field(..., min_length=1)


class AgentTurnResponse(BaseModel):
    """Structured output for a single agent conversational turn."""

    spoken_text: str = Field(..., min_length=1)
    escalate_to_owner: bool = False
    escalation_reason: EscalationReason = EscalationReason.NONE
    matched_product_id: str | None = None
    grounded_sources: list[str] = Field(default_factory=list)
    suggested_next_action: str = "continue_conversation"
    used_llm: bool = False
    queue_status: QueueLeadStatus | None = None


class EscalationActionType(str, Enum):
    """Recommended owner escalation action types."""

    LIVE_TRANSFER = "live_transfer"
    PRIORITY_OWNER_CALLBACK = "priority_owner_callback"


class CallSessionState(str, Enum):
    """Lifecycle states for a simulated or adapter-backed call session."""

    QUEUED = "queued"
    RINGING = "ringing"
    CONNECTED = "connected"
    ESCALATED = "escalated"
    COMPLETED = "completed"
    FAILED = "failed"


class CallbackLogEntry(BaseModel):
    """Structured JSONL log entry for a single conversational turn."""

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    lead_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    ad_campaign: str = Field(..., min_length=1)
    turn_type: str = Field(..., min_length=1)
    customer_message: str = ""
    agent_spoken_text: str = Field(..., min_length=1)
    matched_product_id: str | None = None
    grounded_sources: list[str] = Field(default_factory=list)
    escalate_to_owner: bool = False
    escalation_reason: EscalationReason = EscalationReason.NONE
    used_llm: bool = False
    audio_in_path: str | None = None
    audio_out_path: str | None = None
    latency_ms: float | None = None


class EscalationRecord(BaseModel):
    """Structured JSONL record for an owner escalation or callback request."""

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    lead_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    ad_campaign: str = Field(..., min_length=1)
    product_interest: str = Field(..., min_length=1)
    matched_product_id: str | None = None
    escalation_reason: EscalationReason
    customer_message: str = ""
    conversation_summary: str = ""
    recommended_action: EscalationActionType = EscalationActionType.PRIORITY_OWNER_CALLBACK
    owner_contact_placeholder: str = "Shop Owner (Placeholder)"
    status: QueueLeadStatus = QueueLeadStatus.ESCALATED


class STTResult(BaseModel):
    """Structured output from Speech-to-Text transcription."""

    transcript: str
    backend_used: str
    fallback_used: bool = False
    audio_path: str | None = None
    latency_ms: float = 0.0


class TTSResult(BaseModel):
    """Structured output from Text-to-Speech synthesis."""

    audio_path: str
    duration_sec: float = 0.0
    backend_used: str
    fallback_used: bool = False
    latency_ms: float = 0.0


class VoiceTurnResult(BaseModel):
    """End-to-end result of a single voice turn."""

    lead_id: str
    transcript: str
    agent_response: AgentTurnResponse
    stt_result: STTResult
    tts_result: TTSResult
    total_latency_ms: float


class InboundAdLeadRequest(BaseModel):
    """Non-PII inbound social-media ad callback inquiry payload."""

    lead_id: str = Field(..., min_length=1)
    customer_name: str = Field(..., min_length=1)
    language_pref: str = Field(default="en", min_length=2)
    ad_campaign: str = Field(..., min_length=1)
    product_interest: str = Field(..., min_length=1)
    status: str = Field(default=QueueLeadStatus.PENDING_CALLBACK.value)


class CallSimulationReport(BaseModel):
    """Summary report for an end-to-end simulated ad-callback call."""

    call_id: str
    lead_id: str
    final_call_state: CallSessionState
    final_lead_status: QueueLeadStatus
    turns_executed: int
    escalated: bool
    escalation_record: EscalationRecord | None = None
    audio_outputs: list[str] = Field(default_factory=list)
