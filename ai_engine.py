"""
ai_engine.py — Optimized Gemini integration for book condition analysis (pages only)
"""

import os
import json
import base64
import logging
import requests
import time
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# ── Gemini Config ─────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# ── Fallback (only if AI completely fails) ────────────────────
FALLBACK_CONDITION = {
    "score": 0.6,
    "confidence": 0.5,
    "issues": ["AI analysis failed — fallback applied"],
}

# ── Strong Prompt (IMPORTANT CHANGE) ──────────────────────────
SYSTEM_PROMPT = """
You are a professional book condition inspector.

ONLY analyze the INNER PAGE images of a book.

DO NOT try to identify:
- title
- author
- ISBN
- publisher

ONLY evaluate physical condition based on:
- yellowing
- stains
- tears
- folds
- writing/marks
- page quality

STRICT FORMAT:
{
  "condition": {
    "score": 0-1,
    "confidence": 0-1,
    "issues": []
  },
  "feedback": "short explanation"
}

RULES:
1. Output ONLY JSON
2. Do NOT include markdown
3. Ensure valid JSON (no trailing commas)
4. score & confidence must be between 0 and 1
5. issues must be a list of strings
"""

# ── Helpers ───────────────────────────────────────────────────
def _encode_image(image_bytes, mime_type):
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": base64.b64encode(image_bytes).decode("utf-8"),
        }
    }


def _build_parts(image_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = [{"text": SYSTEM_PROMPT}]

    for img in image_data:
        parts.append(_encode_image(img["bytes"], img["mime_type"]))

    parts.append({"text": "Return ONLY JSON"})
    return parts


def _safe_parse(text):
    try:
        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.splitlines()[1:-1])

        return json.loads(cleaned)

    except Exception as e:
        logger.error(f"❌ JSON parse failed: {e}")
        logger.error(f"🧾 Raw response: {text}")
        return None


def _validate_condition(parsed):
    condition = parsed.get("condition", {})

    score = condition.get("score")
    confidence = condition.get("confidence")

    if not isinstance(score, (int, float)) or not (0 <= score <= 1):
        raise ValueError("Invalid score")

    if not isinstance(confidence, (int, float)) or not (0 <= confidence <= 1):
        raise ValueError("Invalid confidence")

    if not isinstance(condition.get("issues"), list):
        condition["issues"] = []

    return parsed


# ── Main Function ─────────────────────────────────────────────
def analyze_book_condition(image_data):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set")

    if not image_data:
        raise ValueError("No images provided for condition analysis")

    logger.info("🚀 Starting condition analysis (pages only)")
    logger.info(f"📄 Page images count: {len(image_data)}")

    parts = _build_parts(image_data)

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "topP": 0.8,
            "maxOutputTokens": 1024,
        },
    }

    raw_text = None

    # ── Retry Mechanism with exponential backoff ───────────────────
    max_retries = 3
    base_delay = 2
    
    for attempt in range(max_retries):
        try:
            logger.info(f"📡 Gemini condition request (attempt {attempt+1}/{max_retries})")

            response = requests.post(
                GEMINI_API_URL,
                params={"key": api_key},
                json=payload,
                timeout=90,
            )

            logger.info(f"📊 API response status: {response.status_code}")

            # 🔥 Handle rate limiting and service unavailable
            if response.status_code in [429, 503, 500]:
                if attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)
                    logger.warning(f"⚠️ API overloaded (status {response.status_code}). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.error(f"❌ API failed after {max_retries} attempts")
                    raise Exception(f"API returned {response.status_code}")

            response.raise_for_status()
            response_json = response.json()

            # 🔥 Better error handling
            if "candidates" not in response_json:
                error_msg = response_json.get("error", {}).get("message", "Unknown error")
                logger.error(f"❌ API error: {error_msg}")
                if attempt < max_retries - 1:
                    time.sleep(base_delay)
                    continue
                raise Exception(f"API error: {error_msg}")

            raw_text = response_json["candidates"][0]["content"]["parts"][0]["text"]

            logger.info("🧠 AI response received successfully")
            logger.debug(f"🧾 Raw text length: {len(raw_text)} chars")

            parsed = _safe_parse(raw_text)

            if parsed:
                parsed = _validate_condition(parsed)

                score = parsed["condition"]["score"]
                confidence = parsed["condition"]["confidence"]

                logger.info(
                    f"✅ Condition analysis OK — score={score:.2f}, confidence={confidence:.2f}"
                )

                return parsed

            raise ValueError("JSON parsing failed")

        except requests.Timeout:
            logger.warning(f"⚠️ Request timeout (attempt {attempt+1})")
            if attempt < max_retries - 1:
                wait_time = base_delay * (2 ** attempt)
                logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error("❌ AI failed after timeout on all attempts")
        except Exception as e:
            logger.warning(f"⚠️ Attempt {attempt+1} failed: {str(e)[:100]}")
            if attempt < max_retries - 1:
                wait_time = base_delay * (2 ** attempt)
                logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error(f"❌ AI failed after {max_retries} attempts: {e}")

    # ── Final fallback ───────────────────────────────────────
    logger.error("⚠️ Using fallback condition")

    return {
        "condition": FALLBACK_CONDITION,
        "feedback": "Could not analyze condition properly. Default applied.",
        "_raw_response": raw_text,
    }