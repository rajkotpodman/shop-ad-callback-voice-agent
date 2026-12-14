"""Optional LLM provider abstraction with strict grounding guardrails and safe fallback."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from pydantic import BaseModel

from src.models import CallbackLead, EscalationReason, Product, ShopProfile

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency guard
    httpx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for optional external LLM calls."""

    provider: str = "none"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 15.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Build configuration from environment variables without hardcoding secrets."""
        return cls(
            provider=os.getenv("LLM_PROVIDER", "none").strip().lower(),
            api_key=os.getenv("LLM_API_KEY", "").strip(),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        )


class LLMGenerationResult(BaseModel):
    """Result returned by LLMProvider with fallback and escalation metadata."""

    text: str
    used_llm: bool = False
    provider_name: str = "deterministic_fallback"
    escalate_requested: bool = False
    escalation_reason: EscalationReason = EscalationReason.NONE
    error: str | None = None


def build_strict_system_prompt(
    shop_profile: ShopProfile,
    product: Product | None,
) -> str:
    """Construct a strict system prompt containing only verified shop and product facts."""
    product_block = "No specific product matched."
    if product is not None:
        faqs_text = "\n".join(
            f"- Q: {faq.question}\n  A: {faq.answer}" for faq in product.faqs
        )
        product_block = (
            f"Product ID: {product.product_id}\n"
            f"Name: {product.name}\n"
            f"Category: {product.category}\n"
            f"Key Features: {'; '.join(product.key_features)}\n"
            f"Customer Benefits: {'; '.join(product.customer_benefits)}\n"
            f"FAQs:\n{faqs_text}"
        )

    return (
        "You are a polite, strictly grounded shop callback voice assistant.\n"
        "RULES:\n"
        "1. ONLY state facts, features, benefits, and policies present in the VERIFIED SHOP DATA below.\n"
        "2. NEVER invent pricing, discounts, stock counts, shipping dates, or technical specs.\n"
        "3. If the customer asks for pricing, custom deals, stock promises, placing an order, "
        "speaking to the owner, or anything not in the VERIFIED SHOP DATA, set escalate_to_owner=true.\n"
        "4. Respond ONLY with valid JSON: "
        '{"spoken_text": "...", "escalate_to_owner": false, "escalation_reason": "none"}.\n\n'
        "VERIFIED SHOP DATA:\n"
        f"Shop Name: {shop_profile.shop_name}\n"
        f"Owner: {shop_profile.owner_name}\n"
        f"Hours: {shop_profile.business_hours}\n"
        f"Warranty: {shop_profile.warranty_policy}\n"
        f"Delivery: {shop_profile.delivery_policy}\n\n"
        f"ACTIVE PRODUCT:\n{product_block}"
    )


class LLMProvider:
    """Optional external LLM client with automatic deterministic fallback."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()

    def is_external_enabled(self) -> bool:
        """Return True only when a supported provider and non-empty API key are configured."""
        return (
            self.config.provider in {"openai_compatible", "gemini"}
            and bool(self.config.api_key)
            and httpx is not None
        )

    def _parse_llm_json(self, raw_content: str, fallback_text: str) -> LLMGenerationResult:
        cleaned = raw_content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()

        data = json.loads(cleaned)
        spoken_text = str(data.get("spoken_text", "")).strip()
        if not spoken_text:
            raise ValueError("LLM JSON missing non-empty spoken_text")

        escalate = bool(data.get("escalate_to_owner", False))
        reason_raw = str(data.get("escalation_reason", "none")).strip()
        try:
            reason = EscalationReason(reason_raw)
        except ValueError:
            reason = (
                EscalationReason.UNKNOWN_INFORMATION
                if escalate
                else EscalationReason.NONE
            )

        return LLMGenerationResult(
            text=spoken_text,
            used_llm=True,
            provider_name=self.config.provider,
            escalate_requested=escalate,
            escalation_reason=reason,
        )

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = httpx.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return body["choices"][0]["message"]["content"]

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        model = self.config.model or "gemini-2.0-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.config.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        response = httpx.post(
            url,
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return body["candidates"][0]["content"]["parts"][0]["text"]

    def generate_grounded_reply(
        self,
        lead: CallbackLead,
        shop_profile: ShopProfile,
        product: Product | None,
        customer_message: str,
        fallback_text: str,
    ) -> LLMGenerationResult:
        """Generate a grounded reply via external LLM or fall back deterministically."""
        if not self.is_external_enabled():
            return LLMGenerationResult(
                text=fallback_text,
                used_llm=False,
                provider_name="deterministic_fallback",
            )

        system_prompt = build_strict_system_prompt(shop_profile, product)
        user_prompt = (
            f"Lead: {lead.customer_name} (Ad Campaign: {lead.ad_campaign}, "
            f"Language: {lead.language_pref})\n"
            f"Customer message: {customer_message}"
        )

        try:
            if self.config.provider == "openai_compatible":
                raw = self._call_openai_compatible(system_prompt, user_prompt)
            else:
                raw = self._call_gemini(system_prompt, user_prompt)
            return self._parse_llm_json(raw, fallback_text)
        except Exception as exc:  # noqa: BLE001 - safe fallback on any API/parse error
            return LLMGenerationResult(
                text=fallback_text,
                used_llm=False,
                provider_name="deterministic_fallback",
                error=str(exc),
            )
