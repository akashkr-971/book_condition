from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


DEFAULT_INR_RATES = {
    "INR": 1.0,
    "USD": 83.0,
    "EUR": 90.0,
    "GBP": 105.0,
    "CAD": 61.0,
    "AUD": 55.0,
    "SGD": 62.0,
    "AED": 23.0,
    "JPY": 0.56,
}

PRICE_WORD_RE = (
    r"(?:m\.?\s*r\.?\s*p\.?|rrp|list\s+price|printed\s+price|retail\s+price|"
    r"selling\s+price|price)"
)
CURRENCY_RE = (
    r"(?:us\$|u\.s\.\$|c\$|a\$|s\$|₹|â‚¹|rs\.?|inr|rupees?|usd|dollars?|"
    r"\$|eur|euros?|€|gbp|pounds?|£|cad|aud|sgd|aed|jpy|yen|¥)"
)
AMOUNT_RE = r"(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:[.,]\d{1,2})?"


@dataclass(frozen=True)
class PriceCandidate:
    amount: float
    currency: str
    amount_in_inr: float
    rate_to_inr: float
    source: str
    confidence: float
    matched_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["amount"] = round(self.amount, 2)
        data["amount_in_inr"] = round(self.amount_in_inr, 2)
        data["rate_to_inr"] = round(self.rate_to_inr, 4)
        data["confidence"] = round(self.confidence, 3)
        return data


def get_exchange_rates() -> dict[str, float]:
    """Return INR conversion rates, optionally overridden by env JSON."""
    rates = DEFAULT_INR_RATES.copy()
    raw = os.getenv("CURRENCY_RATES_INR")

    if not raw:
        return rates

    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError:
        return rates

    for currency, value in overrides.items():
        code = str(currency).upper()
        if code in rates and isinstance(value, (int, float)) and value > 0:
            rates[code] = float(value)

    return rates


def normalize_currency(token: str | None, default: str = "INR") -> str:
    if not token:
        return default

    normalized = token.strip().lower().replace(" ", "")

    if normalized in {"₹", "â‚¹", "rs", "rs.", "inr", "rupee", "rupees"}:
        return "INR"
    if normalized in {"us$", "u.s.$", "usd", "$", "dollar", "dollars"}:
        return "USD"
    if normalized in {"eur", "euro", "euros", "€"}:
        return "EUR"
    if normalized in {"gbp", "pound", "pounds", "£"}:
        return "GBP"
    if normalized in {"cad", "c$"}:
        return "CAD"
    if normalized in {"aud", "a$"}:
        return "AUD"
    if normalized in {"sgd", "s$"}:
        return "SGD"
    if normalized == "aed":
        return "AED"
    if normalized in {"jpy", "yen", "¥"}:
        return "JPY"

    return default


def parse_amount(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value > 0:
        return float(value)

    if not isinstance(value, str):
        return None

    cleaned = value.strip()
    if not cleaned:
        return None

    cleaned = re.sub(r"[^\d,.\s]", "", cleaned).replace(" ", "")
    if not cleaned:
        return None

    if "," in cleaned and "." not in cleaned:
        last_group = cleaned.rsplit(",", 1)[-1]
        cleaned = cleaned.replace(",", ".") if len(last_group) in {1, 2} else cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", "")

    try:
        amount = float(Decimal(cleaned))
    except (InvalidOperation, ValueError):
        return None

    return amount if amount > 0 else None


def build_price_candidate(
    amount: Any,
    currency: str | None = "INR",
    source: str = "unknown",
    matched_text: str | None = None,
    confidence: float = 0.7,
) -> PriceCandidate | None:
    parsed_amount = parse_amount(amount)
    if parsed_amount is None:
        return None

    code = normalize_currency(currency)
    rate = get_exchange_rates().get(code)
    if rate is None:
        return None

    amount_in_inr = parsed_amount * rate
    if not _is_reasonable_price(parsed_amount, code, amount_in_inr):
        return None

    return PriceCandidate(
        amount=parsed_amount,
        currency=code,
        amount_in_inr=amount_in_inr,
        rate_to_inr=rate,
        source=source,
        confidence=confidence,
        matched_text=matched_text,
    )


def detect_price_from_text(text: str, source: str = "ocr") -> PriceCandidate | None:
    if not text:
        return None

    normalized = _normalize_ocr_text(text)
    patterns = [
        (
            "keyword_currency_amount",
            rf"{PRICE_WORD_RE}[\s:.-]{{0,20}}(?P<currency>{CURRENCY_RE})\s*(?P<amount>{AMOUNT_RE})",
            0.98,
        ),
        (
            "keyword_amount_currency",
            rf"{PRICE_WORD_RE}[\s:.-]{{0,20}}(?P<amount>{AMOUNT_RE})\s*(?P<currency>{CURRENCY_RE})",
            0.95,
        ),
        (
            "currency_amount",
            rf"(?P<currency>{CURRENCY_RE})\s*(?P<amount>{AMOUNT_RE})",
            0.88,
        ),
        (
            "amount_currency",
            rf"(?P<amount>{AMOUNT_RE})\s*(?P<currency>{CURRENCY_RE})",
            0.82,
        ),
        (
            "keyword_amount",
            rf"{PRICE_WORD_RE}[\s:.-]{{0,20}}(?P<amount>{AMOUNT_RE})",
            0.72,
        ),
        (
            "slash_suffix",
            rf"(?P<amount>{AMOUNT_RE})\s*/-",
            0.62,
        ),
    ]

    candidates: list[tuple[float, PriceCandidate]] = []
    for name, pattern, base_confidence in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            amount = match.groupdict().get("amount")
            currency = match.groupdict().get("currency") or "INR"
            context = _context(normalized, match.start(), match.end())
            confidence = _score_context(name, base_confidence, context)
            if confidence < 0.45:
                continue

            candidate = build_price_candidate(
                amount=amount,
                currency=currency,
                source=source,
                matched_text=match.group(0).strip(),
                confidence=confidence,
            )
            if candidate:
                candidates.append((confidence, candidate))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1].amount_in_inr), reverse=True)
    return candidates[0][1]


def price_from_structured_data(data: dict[str, Any], source: str = "ai_json") -> PriceCandidate | None:
    if not isinstance(data, dict):
        return None

    amount = (
        data.get("original_price")
        or data.get("printed_price")
        or data.get("price")
        or data.get("amount")
        or data.get("estimated_price")
    )

    if isinstance(amount, str):
        parsed_from_text = detect_price_from_text(amount, source=source)
        if parsed_from_text:
            return parsed_from_text

    currency = (
        data.get("currency")
        or data.get("price_currency")
        or data.get("original_currency")
        or "INR"
    )
    evidence = data.get("evidence") or data.get("matched_text")
    confidence = data.get("confidence") if isinstance(data.get("confidence"), (int, float)) else 0.85

    return build_price_candidate(
        amount=amount,
        currency=currency,
        source=source,
        matched_text=evidence,
        confidence=float(confidence),
    )


def coerce_price_to_inr(value: Any, source: str = "metadata") -> PriceCandidate | None:
    if isinstance(value, PriceCandidate):
        return value

    if isinstance(value, dict):
        if "amount_in_inr" in value:
            return build_price_candidate(
                value.get("amount_in_inr"),
                "INR",
                source=value.get("source") or source,
                matched_text=value.get("matched_text"),
                confidence=value.get("confidence") or 0.65,
            )
        return price_from_structured_data(value, source=source)

    return build_price_candidate(value, "INR", source=source, confidence=0.55)


def _normalize_ocr_text(text: str) -> str:
    replacements = {
        "MR?": "MRP",
        "M.R.P": "MRP",
        "R5": "Rs",
        "RS": "Rs",
        "INR.": "INR",
    }
    normalized = text.replace("\n", " ")
    for before, after in replacements.items():
        normalized = normalized.replace(before, after)
    return re.sub(r"\s+", " ", normalized)


def _context(text: str, start: int, end: int, radius: int = 45) -> str:
    return text[max(0, start - radius): min(len(text), end + radius)].lower()


def _score_context(pattern_name: str, base: float, context: str) -> float:
    score = base

    if re.search(PRICE_WORD_RE, context, flags=re.IGNORECASE):
        score += 0.08
    if re.search(r"\b(isbn|barcode|ean|upc)\b", context, flags=re.IGNORECASE):
        score -= 0.35
    if re.search(r"\b(19|20)\d{2}\b", context) and not re.search(PRICE_WORD_RE, context, flags=re.IGNORECASE):
        score -= 0.18
    if pattern_name in {"keyword_currency_amount", "keyword_amount_currency"}:
        score += 0.05

    return max(0.0, min(1.0, score))


def _is_reasonable_price(amount: float, currency: str, amount_in_inr: float) -> bool:
    if amount <= 0 or amount_in_inr <= 0:
        return False

    if currency == "JPY":
        return 50 <= amount <= 100000 and 20 <= amount_in_inr <= 75000

    if currency == "INR":
        return 20 <= amount <= 50000

    return 0.25 <= amount <= 1000 and 20 <= amount_in_inr <= 75000
