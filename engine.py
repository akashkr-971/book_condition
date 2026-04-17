"""
engine.py - Deterministic scoring and pricing logic for book resale.

All calculations here are pure functions with no external dependencies.
"""


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp a float value between minimum and maximum, inclusive."""
    return max(minimum, min(maximum, value))


def safe_value(value, default: float = 0.5) -> float:
    if not isinstance(value, (int, float)):
        return default
    return float(value)


def adjusted_score(score: float, confidence: float) -> float:
    """
    Blend raw condition score with model confidence.

    Low-confidence model output is pulled toward a neutral used-book score
    instead of becoming an extreme discount by accident.
    """
    score = clamp(safe_value(score), 0.0, 1.0)
    confidence = clamp(safe_value(confidence), 0.0, 1.0)
    neutral_score = 0.65
    raw = (score * confidence) + (neutral_score * (1 - confidence))
    return clamp(raw, 0.35, 0.95)


def calculate_price(score: float, confidence: float, base_price: float) -> float:
    """
    Price flow:
    1. Start from the detected original printed price.
    2. Reduce it by 30% to get the resale baseline.
    3. Apply the condition multiplier for additional condition-based reduction.
    """
    base_price = safe_value(base_price, default=0.0)
    if base_price <= 0:
        return 0.0

    resale_base = base_price * 0.70
    condition_multiplier = adjusted_score(score, confidence)
    final = resale_base * condition_multiplier

    minimum_price = min(100.0, resale_base)
    return round(max(final, minimum_price), 2)


def get_condition_label(score: float, confidence: float) -> str:
    adj = adjusted_score(score, confidence)

    if adj >= 0.90:
        return "Mint / Like New"
    if adj >= 0.75:
        return "Very Good"
    if adj >= 0.55:
        return "Good"
    if adj >= 0.35:
        return "Fair"
    return "Poor"


def build_pricing_breakdown(
    score: float,
    confidence: float,
    base_price: float = 500.0,
) -> dict:
    """
    Return a pricing breakdown for API responses and debugging.
    """
    base_price = safe_value(base_price, default=0.0)
    adj = adjusted_score(score, confidence)
    resale_base = base_price * 0.70
    final = calculate_price(score, confidence, base_price)

    return {
        "base_price": round(base_price, 2),
        "raw_score": round(score, 4) if isinstance(score, (int, float)) else None,
        "confidence": round(confidence, 4) if isinstance(confidence, (int, float)) else None,
        "adjusted_score": round(adj, 4),
        "initial_resale_discount_percent": 30,
        "resale_base_after_30_percent": round(resale_base, 2),
        "condition_multiplier": round(adj, 4),
        "condition_discount_percent": round((1 - adj) * 100, 2),
        "condition_label": get_condition_label(score, confidence),
        "final_price": round(final, 2),
        "price_ratio": round(final / base_price, 4) if base_price else None,
    }
