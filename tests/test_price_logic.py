import unittest

from engine import build_pricing_breakdown, calculate_price
from price_utils import detect_price_from_text


class PriceExtractionTests(unittest.TestCase):
    def test_extracts_inr_price(self):
        price = detect_price_from_text("MRP Rs. 499/-", source="test")

        self.assertIsNotNone(price)
        self.assertEqual(price.currency, "INR")
        self.assertEqual(price.amount_in_inr, 499)

    def test_extracts_usd_price_and_converts_to_inr(self):
        price = detect_price_from_text("List Price: $19.99", source="test")

        self.assertIsNotNone(price)
        self.assertEqual(price.currency, "USD")
        self.assertAlmostEqual(price.amount_in_inr, 1659.17, places=2)

    def test_extracts_euro_price_with_decimal_comma(self):
        price = detect_price_from_text("Printed price EUR 12,50", source="test")

        self.assertIsNotNone(price)
        self.assertEqual(price.currency, "EUR")
        self.assertEqual(price.amount, 12.5)


class PricingFormulaTests(unittest.TestCase):
    def test_applies_30_percent_reduction_then_condition(self):
        final_price = calculate_price(score=0.8, confidence=0.9, base_price=1000)

        self.assertEqual(final_price, 549.5)

    def test_breakdown_exposes_resale_base_and_condition_multiplier(self):
        breakdown = build_pricing_breakdown(score=0.8, confidence=0.9, base_price=1000)

        self.assertEqual(breakdown["resale_base_after_30_percent"], 700)
        self.assertEqual(breakdown["initial_resale_discount_percent"], 30)
        self.assertEqual(breakdown["condition_multiplier"], 0.785)


if __name__ == "__main__":
    unittest.main()
