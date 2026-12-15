"""Tests for SHOP_PRODUCTS_FILE resolution and custom shop catalog validation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.knowledge_loader import load_shop_knowledge, resolve_products_path

REPO_ROOT = Path(__file__).resolve().parent.parent
MY_SHOP_PRODUCTS_PATH = REPO_ROOT / "data" / "my_shop_products.json"


class CustomShopCatalogTests(unittest.TestCase):
    """Verify SHOP_PRODUCTS_FILE env resolution and custom catalog schema support."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="custom_shop_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_resolve_products_path_defaults_to_sample(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            resolved = resolve_products_path()
            self.assertEqual(resolved, Path("data/sample_products.json"))

    def test_shop_products_file_override_and_schema_preservation(self) -> None:
        custom_payload = {
            "shop_profile": {
                "shop_name": "Demo Custom Shop",
                "city": "Rajkot",
                "working_hours": "10:00 AM - 8:30 PM",
                "supported_languages": ["gu", "hi", "en"],
                "escalation_rules": {
                    "escalate_on_custom_discount": True,
                    "escalate_on_bulk_order": True,
                    "escalate_on_unknown_question": True,
                    "owner_handoff_message": "Connecting you to the shop owner.",
                },
            },
            "products": [
                {
                    "product_id": "PROD-001",
                    "name": "Fast GaN 65W Charger",
                    "category": "Mobile & Laptop Accessories",
                    "price_inr": 1499,
                    "stock_status": "in_stock",
                    "key_features": ["65W Type-C PD"],
                    "customer_benefits": ["Charges in half the time"],
                    "warranty": "1 year replacement warranty",
                    "faqs": [
                        {
                            "question": "Does it support phones and laptops?",
                            "answer": "Yes, any Type-C PD device.",
                        }
                    ],
                }
            ],
        }
        custom_file = self.temp_dir / "custom_products.json"
        custom_file.write_text(json.dumps(custom_payload), encoding="utf-8")

        with patch.dict(os.environ, {"SHOP_PRODUCTS_FILE": str(custom_file)}, clear=True):
            knowledge = load_shop_knowledge()

        self.assertEqual(knowledge.shop_profile.shop_name, "Demo Custom Shop")
        self.assertEqual(knowledge.shop_profile.business_hours, "10:00 AM - 8:30 PM")
        self.assertTrue(
            knowledge.shop_profile.escalation_rules.get("escalate_on_custom_discount")
        )
        self.assertEqual(len(knowledge.products), 1)
        product = knowledge.products[0]
        self.assertEqual(product.product_id, "PROD-001")
        self.assertEqual(product.stock_status, "in_stock")
        self.assertEqual(product.warranty, "1 year replacement warranty")
        self.assertEqual(product.customer_benefits, ["Charges in half the time"])

    @unittest.skipUnless(
        MY_SHOP_PRODUCTS_PATH.exists(),
        "Local gitignored data/my_shop_products.json not present",
    )
    def test_local_my_shop_products_file_loads_cleanly(self) -> None:
        with patch.dict(
            os.environ, {"SHOP_PRODUCTS_FILE": str(MY_SHOP_PRODUCTS_PATH)}, clear=True
        ):
            knowledge = load_shop_knowledge()

        self.assertEqual(
            knowledge.shop_profile.shop_name, "આયુષ મોબાઇલ એન્ડ કોમ્પ્યુટર"
        )
        self.assertTrue(
            knowledge.shop_profile.escalation_rules.get("escalate_on_bulk_order")
        )
        self.assertEqual(knowledge.products[0].product_id, "PROD-001")
        self.assertEqual(len(knowledge.products[0].customer_benefits), 3)


if __name__ == "__main__":
    unittest.main()
