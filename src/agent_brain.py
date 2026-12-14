"""Deterministic, strictly grounded conversation and escalation engine."""

from __future__ import annotations

import re

from src.knowledge_loader import KnowledgeRepository, tokenize
from src.llm_provider import LLMProvider
from src.models import (
    AgentTurnResponse,
    CallbackLead,
    EscalationReason,
    Product,
    ShopProfile,
)

_OWNER_REQUEST_PATTERNS = (
    r"\bowner\b",
    r"\bmanager\b",
    r"\bhuman\b",
    r"\breal person\b",
    r"\bspeak to someone\b",
    r"\btalk to someone\b",
    r"\bcall me back\b",
    r"\btransfer me\b",
)

_ORDER_PATTERNS = (
    r"\border\b",
    r"\bbuy\b",
    r"\bpurchase\b",
    r"\bcheckout\b",
    r"\bpay\b",
    r"\bpayment\b",
    r"\bbook one\b",
    r"\breserve\b",
)

_PRICING_PATTERNS = (
    r"\bprice\b",
    r"\bpricing\b",
    r"\bcost\b",
    r"\bhow much\b",
    r"\bdiscount\b",
    r"\bdeal\b",
    r"\bwholesale\b",
    r"\bbulk\b",
    r"\bquote\b",
    r"\bnegotiate\b",
    r"\boffer\b",
    r"\bin stock\b",
    r"\bstock\b",
    r"\bhow many left\b",
)

_UNGROUNDED_CLAIM_PATTERNS = (
    r"[$€£]\s*\d+",
    r"\b\d+\s*(?:usd|dollars|euros|inr|rupees)\b",
    r"\b\d+\s*%\s*off\b",
    r"\bin stock\b",
    r"\bunits? left\b",
    r"\bguaranteed delivery tomorrow\b",
)

_FEATURE_KEYWORDS = frozenset({"feature", "features", "spec", "specs", "specification", "details", "include"})
_BENEFIT_KEYWORDS = frozenset({"benefit", "benefits", "why", "good", "help", "advantage", "advantages"})
_WARRANTY_KEYWORDS = frozenset({"warranty", "guarantee"})
_DELIVERY_KEYWORDS = frozenset({"delivery", "shipping", "ship", "deliver"})
_HOURS_KEYWORDS = frozenset({"hours", "open", "timing", "timings", "schedule"})
_CLOSING_KEYWORDS = frozenset({"bye", "goodbye", "thanks", "thank", "ok", "okay", "great", "got"})


def _matches_any_pattern(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def _build_verified_corpus(shop: ShopProfile, product: Product | None) -> str:
    parts = [
        shop.shop_name,
        shop.tagline,
        shop.owner_name,
        shop.business_hours,
        shop.warranty_policy,
        shop.delivery_policy,
    ]
    if product is not None:
        parts.extend([product.name, product.category])
        parts.extend(product.key_features)
        parts.extend(product.customer_benefits)
        for faq in product.faqs:
            parts.append(faq.question)
            parts.append(faq.answer)
    return " ".join(parts).lower()


def passes_grounding_post_check(
    candidate_text: str,
    shop: ShopProfile,
    product: Product | None,
) -> bool:
    """Reject LLM outputs that introduce unverified prices, discounts, or stock claims."""
    corpus = _build_verified_corpus(shop, product)
    lowered = candidate_text.lower()
    for pattern in _UNGROUNDED_CLAIM_PATTERNS:
        match = re.search(pattern, lowered)
        if match and match.group(0) not in corpus:
            return False
    return True


class CallbackAgentBrain:
    """Strictly grounded callback agent that answers only from loaded shop data."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.repo = repository
        self.llm_provider = llm_provider or LLMProvider()

    def _escalation_response(
        self,
        reason: EscalationReason,
        message: str,
        product: Product | None = None,
    ) -> AgentTurnResponse:
        return AgentTurnResponse(
            spoken_text=message,
            escalate_to_owner=True,
            escalation_reason=reason,
            matched_product_id=product.product_id if product else None,
            grounded_sources=["shop_profile.owner_name"],
            suggested_next_action="trigger_owner_callback",
        )

    def build_opening_greeting(self, lead: CallbackLead) -> tuple[AgentTurnResponse, Product | None]:
        """Generate the initial outbound callback greeting for an ad-inquiry lead."""
        shop = self.repo.knowledge.shop_profile
        product = self.repo.find_product_by_name(lead.product_interest)

        if product is None:
            response = self._escalation_response(
                reason=EscalationReason.UNMATCHED_PRODUCT,
                message=(
                    f"Hello {lead.customer_name}, this is the assistant from {shop.shop_name} "
                    f"following up on your inquiry from our {lead.ad_campaign} ad. "
                    f"I do not have verified details for '{lead.product_interest}' in my catalog, "
                    f"so I am flagging this for {shop.owner_name} to follow up with you directly."
                ),
            )
            return response, None

        features_text = "; ".join(product.key_features[:2])
        benefits_text = "; ".join(product.customer_benefits[:2])
        spoken = (
            f"Hello {lead.customer_name}, this is the virtual assistant from {shop.shop_name} "
            f"calling back regarding your inquiry from our {lead.ad_campaign} ad about the "
            f"{product.name}. Key features include: {features_text}. "
            f"Customers love it because: {benefits_text}. "
            "What questions can I answer for you about this product?"
        )
        response = AgentTurnResponse(
            spoken_text=spoken,
            escalate_to_owner=False,
            escalation_reason=EscalationReason.NONE,
            matched_product_id=product.product_id,
            grounded_sources=[
                "shop_profile.shop_name",
                f"{product.product_id}.key_features",
                f"{product.product_id}.customer_benefits",
            ],
            suggested_next_action="await_customer_question",
        )
        return response, product

    def _finalize_grounded_reply(
        self,
        lead: CallbackLead,
        customer_message: str,
        product: Product | None,
        fallback_text: str,
        grounded_sources: list[str],
        next_action: str = "continue_conversation",
    ) -> AgentTurnResponse:
        """Optionally refine phrasing via LLMProvider while enforcing strict grounding."""
        shop = self.repo.knowledge.shop_profile
        if not self.llm_provider.is_external_enabled():
            return AgentTurnResponse(
                spoken_text=fallback_text,
                matched_product_id=product.product_id if product else None,
                grounded_sources=grounded_sources,
                suggested_next_action=next_action,
                used_llm=False,
            )

        llm_result = self.llm_provider.generate_grounded_reply(
            lead=lead,
            shop_profile=shop,
            product=product,
            customer_message=customer_message,
            fallback_text=fallback_text,
        )
        if llm_result.escalate_requested:
            return self._escalation_response(
                reason=llm_result.escalation_reason
                if llm_result.escalation_reason != EscalationReason.NONE
                else EscalationReason.UNKNOWN_INFORMATION,
                message=(
                    f"I want to be accurate, so I am escalating this request to "
                    f"{shop.owner_name} to follow up with you directly."
                ),
                product=product,
            )

        if llm_result.used_llm and not passes_grounding_post_check(
            llm_result.text, shop, product
        ):
            return AgentTurnResponse(
                spoken_text=fallback_text,
                matched_product_id=product.product_id if product else None,
                grounded_sources=grounded_sources,
                suggested_next_action=next_action,
                used_llm=False,
            )

        return AgentTurnResponse(
            spoken_text=llm_result.text,
            matched_product_id=product.product_id if product else None,
            grounded_sources=grounded_sources,
            suggested_next_action=next_action,
            used_llm=llm_result.used_llm,
        )

    def handle_customer_turn(
        self,
        lead: CallbackLead,
        customer_message: str,
        active_product: Product | None = None,
    ) -> tuple[AgentTurnResponse, Product | None]:
        """Process a customer utterance and return a strictly grounded response."""
        shop = self.repo.knowledge.shop_profile
        text = customer_message.strip()
        if not text:
            return (
                AgentTurnResponse(
                    spoken_text="I didn't catch that. Could you please repeat your question?",
                    matched_product_id=active_product.product_id if active_product else None,
                    suggested_next_action="await_customer_question",
                ),
                active_product,
            )

        if _matches_any_pattern(text, _OWNER_REQUEST_PATTERNS):
            return (
                self._escalation_response(
                    reason=EscalationReason.CUSTOMER_REQUESTED_OWNER,
                    message=(
                        f"Certainly, {lead.customer_name}. I will arrange for {shop.owner_name} "
                        f"at {shop.shop_name} to call you back directly."
                    ),
                    product=active_product,
                ),
                active_product,
            )

        if _matches_any_pattern(text, _ORDER_PATTERNS):
            return (
                self._escalation_response(
                    reason=EscalationReason.ORDER_OR_PURCHASE_REQUEST,
                    message=(
                        f"I'd be happy to help you get started with an order. Because orders are "
                        f"confirmed directly by the shop, I am escalating your request to "
                        f"{shop.owner_name} to complete the purchase with you."
                    ),
                    product=active_product,
                ),
                active_product,
            )

        if _matches_any_pattern(text, _PRICING_PATTERNS):
            return (
                self._escalation_response(
                    reason=EscalationReason.CUSTOM_PRICING_OR_NEGOTIATION,
                    message=(
                        f"Pricing, discounts, and custom quotes are handled directly by "
                        f"{shop.owner_name}. I am logging an owner callback so they can share "
                        f"exact pricing with you."
                    ),
                    product=active_product,
                ),
                active_product,
            )

        mentioned_product = self.repo.find_product_by_name(text)
        product = mentioned_product or active_product
        if product is None:
            product = self.repo.find_product_by_name(lead.product_interest)

        tokens = tokenize(text)

        if tokens & _HOURS_KEYWORDS:
            return (
                self._finalize_grounded_reply(
                    lead=lead,
                    customer_message=text,
                    product=product,
                    fallback_text=f"{shop.shop_name} is open {shop.business_hours}.",
                    grounded_sources=["shop_profile.business_hours"],
                ),
                product,
            )

        if tokens & _DELIVERY_KEYWORDS:
            return (
                self._finalize_grounded_reply(
                    lead=lead,
                    customer_message=text,
                    product=product,
                    fallback_text=shop.delivery_policy,
                    grounded_sources=["shop_profile.delivery_policy"],
                ),
                product,
            )

        if product is not None:
            matched_faq = self.repo.match_faq(product, text)
            if matched_faq is not None:
                return (
                    self._finalize_grounded_reply(
                        lead=lead,
                        customer_message=text,
                        product=product,
                        fallback_text=matched_faq.answer,
                        grounded_sources=[f"{product.product_id}.faqs"],
                    ),
                    product,
                )

            if tokens & _WARRANTY_KEYWORDS:
                return (
                    self._finalize_grounded_reply(
                        lead=lead,
                        customer_message=text,
                        product=product,
                        fallback_text=shop.warranty_policy,
                        grounded_sources=["shop_profile.warranty_policy"],
                    ),
                    product,
                )

            wants_features = bool(tokens & _FEATURE_KEYWORDS)
            wants_benefits = bool(tokens & _BENEFIT_KEYWORDS)
            if wants_features or wants_benefits or mentioned_product is not None:
                parts: list[str] = []
                sources: list[str] = []
                if wants_features or mentioned_product is not None:
                    parts.append(
                        f"Key features of the {product.name}: " + "; ".join(product.key_features) + "."
                    )
                    sources.append(f"{product.product_id}.key_features")
                if wants_benefits or mentioned_product is not None:
                    parts.append(
                        "Customer benefits: " + "; ".join(product.customer_benefits) + "."
                    )
                    sources.append(f"{product.product_id}.customer_benefits")
                return (
                    self._finalize_grounded_reply(
                        lead=lead,
                        customer_message=text,
                        product=product,
                        fallback_text=" ".join(parts),
                        grounded_sources=sources,
                    ),
                    product,
                )

        if tokens and tokens <= _CLOSING_KEYWORDS:
            return (
                AgentTurnResponse(
                    spoken_text=(
                        f"You're welcome, {lead.customer_name}! Thank you for your interest in "
                        f"{shop.shop_name}. Have a great day!"
                    ),
                    matched_product_id=product.product_id if product else None,
                    grounded_sources=["shop_profile.shop_name"],
                    suggested_next_action="end_call",
                ),
                product,
            )

        return (
            self._escalation_response(
                reason=EscalationReason.UNKNOWN_INFORMATION,
                message=(
                    f"I want to be accurate and I don't have that specific detail in my verified "
                    f"shop product guide. I will escalate this to {shop.owner_name} so they can "
                    f"follow up with you directly."
                ),
                product=product,
            ),
            product,
        )
