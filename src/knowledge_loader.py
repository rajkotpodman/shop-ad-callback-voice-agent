"""Load, validate, and search shop product knowledge and callback leads."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from src.models import CallbackLead, Product, ProductFAQ, ShopKnowledgeBase

DEFAULT_PRODUCTS_FILE = "data/sample_products.json"


def resolve_products_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve products JSON path from explicit arg, SHOP_PRODUCTS_FILE, SHOP_PRODUCTS_PATH, or default."""
    if explicit_path is not None:
        return Path(explicit_path)
    env_path = (
        os.getenv("SHOP_PRODUCTS_FILE")
        or os.getenv("SHOP_PRODUCTS_PATH")
        or DEFAULT_PRODUCTS_FILE
    )
    return Path(env_path.strip())

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "use",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str) -> set[str]:
    """Extract normalized content tokens from text for grounded matching."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOP_WORDS and len(w) > 1}


def load_shop_knowledge(products_path: str | Path | None = None) -> ShopKnowledgeBase:
    """Load and validate shop profile and products from a JSON file."""
    path = resolve_products_path(products_path)
    if not path.exists():
        raise FileNotFoundError(f"Products knowledge file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    return ShopKnowledgeBase.model_validate(raw_data)


def load_callback_leads(leads_path: str | Path) -> list[CallbackLead]:
    """Load and validate inbound ad-inquiry callback leads from a CSV file."""
    path = Path(leads_path)
    if not path.exists():
        raise FileNotFoundError(f"Leads CSV file not found: {path}")

    leads: list[CallbackLead] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cleaned = {k: (v.strip() if v is not None else "") for k, v in row.items()}
            leads.append(CallbackLead.model_validate(cleaned))

    return leads


class KnowledgeRepository:
    """In-memory grounded lookup helper over the validated shop knowledge base."""

    def __init__(self, knowledge: ShopKnowledgeBase) -> None:
        self.knowledge = knowledge

    def list_product_names(self) -> list[str]:
        """Return all product names in the catalog."""
        return [product.name for product in self.knowledge.products]

    def find_product_by_name(self, name_or_query: str) -> Product | None:
        """Find a product by exact, substring, or strong token match."""
        query_norm = name_or_query.strip().lower()
        if not query_norm:
            return None

        for product in self.knowledge.products:
            if product.name.lower() == query_norm:
                return product

        for product in self.knowledge.products:
            if query_norm in product.name.lower() or product.name.lower() in query_norm:
                return product

        query_tokens = tokenize(query_norm)
        if not query_tokens:
            return None

        best_product: Product | None = None
        best_score = 0
        for product in self.knowledge.products:
            product_tokens = tokenize(f"{product.name} {product.category}")
            overlap = len(query_tokens & product_tokens)
            if overlap > best_score:
                best_score = overlap
                best_product = product

        return best_product if best_score >= 1 else None

    def match_faq(self, product: Product, customer_query: str) -> ProductFAQ | None:
        """Return the best matching FAQ for a product if token overlap is sufficient."""
        query_tokens = tokenize(customer_query)
        if not query_tokens:
            return None

        best_faq: ProductFAQ | None = None
        best_ratio = 0.0
        best_overlap = 0

        for faq in product.faqs:
            faq_tokens = tokenize(faq.question)
            if not faq_tokens:
                continue
            overlap = len(query_tokens & faq_tokens)
            ratio = overlap / min(len(query_tokens), len(faq_tokens))
            if overlap > best_overlap or (overlap == best_overlap and ratio > best_ratio):
                best_overlap = overlap
                best_ratio = ratio
                best_faq = faq

        if best_overlap >= 2 or (best_overlap >= 1 and best_ratio >= 0.5):
            return best_faq
        return None
