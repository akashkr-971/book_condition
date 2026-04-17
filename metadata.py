import cv2
import numpy as np
from pyzbar.pyzbar import decode
import requests
import os
import base64
import json
import logging
import pytesseract
import re
import time

from price_utils import (
    PriceCandidate,
    build_price_candidate,
    detect_price_from_text,
    price_from_structured_data,
)

logger = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"


# ─────────────────────────────────────────────
# 🧠 Normalize ISBN
# ─────────────────────────────────────────────
def normalize_isbn(code: str):
    if not code:
        return None

    code = code.replace("-", "").strip()

    if len(code) == 13 and code.isdigit():
        return code

    if len(code) == 10:
        return "978" + code[:-1]

    return code


# ─────────────────────────────────────────────
# 📦 Barcode extraction (optional fallback)
# ─────────────────────────────────────────────
def extract_barcode(image_bytes):
    logger.info("🔍 Attempting barcode detection...")

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    barcodes = decode(img)

    for barcode in barcodes:
        code = barcode.data.decode("utf-8")
        normalized = normalize_isbn(code)
        logger.info(f"📦 Barcode detected: {normalized}")
        return normalized

    logger.warning("⚠️ No barcode detected")
    return None


# ─────────────────────────────────────────────
# 🌐 Google Books API
# ─────────────────────────────────────────────
def fetch_book_metadata(isbn):
    try:
        logger.info(f"🌐 Fetching metadata for ISBN: {isbn}")

        url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"
        res = requests.get(url, timeout=10)

        logger.info(f"🌐 API status: {res.status_code}")

        if res.status_code != 200:
            logger.error("❌ API request failed")
            return None

        data = res.json()

        if "items" not in data:
            logger.warning("⚠️ ISBN not found in Google Books")
            return None

        info = data["items"][0]["volumeInfo"]

        metadata = {
            "isbn": isbn,
            "title": info.get("title"),
            "author": ", ".join(info.get("authors", [])),
            "publisher": info.get("publisher"),
            "thumbnail": info.get("imageLinks", {}).get("thumbnail"),
            "base_price": None  # 🔥 IMPORTANT: no fallback
        }

        logger.info(f"📖 Metadata extracted (API): {metadata}")

        return metadata

    except Exception as e:
        logger.error(f"❌ API error: {e}")
        return None


# ─────────────────────────────────────────────
# 🤖 Extract metadata using AI (cover images)
# ─────────────────────────────────────────────
def extract_metadata_ai(front_bytes, back_bytes):
    """Extract metadata using AI with retry logic."""
    import time
    
    api_key = os.getenv("GEMINI_API_KEY")
    logger.info("🤖 Starting AI metadata extraction...")

    prompt = """
You are an expert in identifying books from cover images.

From the FRONT and BACK cover images, extract:

- title: Book title
- author: Author name(s)
- isbn: ISBN if visible (can be null)
- publisher: Publisher name
- estimated_price: Estimated market price in INR (can be null)
- confidence: Your confidence (0.0 to 1.0) that the data is correct

Return ONLY valid JSON (no markdown, no extra text):

{
  "title": "string or null",
  "author": "string or null",
  "isbn": "string or null",
  "publisher": "string or null",
  "estimated_price": number or null,
  "confidence": 0.0 to 1.0
}
"""

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(front_bytes).decode()
                    }
                },
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(back_bytes).decode()
                    }
                }
            ]
        }]
    }

    # 🔥 RETRY LOGIC
    max_retries = 3
    base_delay = 2
    
    for attempt in range(max_retries):
        try:
            res = requests.post(
                GEMINI_URL,
                params={"key": api_key},
                json=payload,
                timeout=40
            )

            logger.info(f"📡 Metadata API status: {res.status_code} (attempt {attempt+1})")

            # Handle rate limiting
            if res.status_code in [429, 503, 500]:
                if attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)
                    logger.warning(f"⚠️ API overloaded. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue

            data = res.json()

            # 🔥 SAFE CHECK
            if "candidates" not in data:
                if "error" in data:
                    logger.error(f"❌ Gemini error: {data.get('error', {})}")
                else:
                    logger.error(f"❌ Unexpected response: {data}")
                if attempt < max_retries - 1:
                    time.sleep(base_delay)
                    continue
                return None

            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()

            if text.startswith("```"):
                text = "\n".join(text.splitlines()[1:-1])

            parsed = json.loads(text)
            logger.info(f"✅ AI metadata extracted: title={parsed.get('title')}, confidence={parsed.get('confidence')}")
            return parsed

        except requests.Timeout:
            logger.warning(f"⚠️ Metadata API timeout (attempt {attempt+1})")
            if attempt < max_retries - 1:
                time.sleep(base_delay * (2 ** attempt))
                continue
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON parse error: {e}")
            if attempt < max_retries - 1:
                time.sleep(base_delay)
                continue
        except Exception as e:
            logger.error(f"❌ Metadata extraction error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(base_delay)
                continue
    
    logger.error(f"❌ Metadata extraction failed after {max_retries} attempts")
    return None


def estimate_price_from_ai(title, author):
    """Estimate price from book title and author with retry logic."""
    
    api_key = os.getenv("GEMINI_API_KEY")
    logger.info(f"🤖 Estimating price for: {title} by {author}")

    if not title or (not isinstance(title, str)):
        logger.warning("⚠️ Invalid title for price estimation")
        return None

    prompt = f"""
Estimate the current market price of this book in Indian Rupees (INR).

Title: {title}
Author: {author if author else 'Unknown'}

Consider:
- Typical textbook prices in India
- Based on book type and publication
- Return a realistic range price

Return ONLY valid JSON:
{{ "estimated_price": number }}

Example:
{{ "estimated_price": 450 }}
"""

    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }]
    }

    # 🔥 RETRY LOGIC
    max_retries = 2
    base_delay = 2
    
    for attempt in range(max_retries):
        try:
            res = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                params={"key": api_key},
                json=payload,
                timeout=30
            )

            if res.status_code in [429, 503, 500]:
                if attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)
                    logger.warning(f"⚠️ API rate limited. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue

            data = res.json()
            
            if "candidates" not in data:
                logger.error(f"❌ Price estimation API error: {data}")
                if attempt < max_retries - 1:
                    time.sleep(base_delay)
                    continue
                return None
            
            text = data["candidates"][0]["content"]["parts"][0]["text"]

            if text.startswith("```"):
                text = "\n".join(text.splitlines()[1:-1])

            parsed = json.loads(text)
            price = parsed.get("estimated_price")
            
            if isinstance(price, (int, float)) and 50 <= price <= 5000:
                logger.info(f"💰 Estimated price: ₹{int(price)}")
                return int(price)
            else:
                logger.warning(f"⚠️ Invalid estimated price: {price}")
                return None

        except (requests.Timeout, json.JSONDecodeError) as e:
            logger.warning(f"⚠️ Price estimation error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(base_delay)
                continue
        except Exception as e:
            logger.error(f"❌ Price estimation failed (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(base_delay)
                continue
    
    logger.error(f"❌ Price estimation failed after {max_retries} attempts")
    return None


# ─────────────────────────────────────────────
# 🧠 Image Preprocessing (IMPROVED)
# ─────────────────────────────────────────────
def preprocess_for_ocr(img):
    """Enhanced preprocessing for better OCR results."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 🔥 UPSCALE: Tesseract works better with larger images
    h, w = gray.shape[:2]
    if w < 800:
        scale = 3 if w < 400 else 2
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    
    # 🔥 DENOISE: Remove noise before processing
    gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # 🔥 CLAHE: Better contrast enhancement than simple scaling
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # 🔥 MORPHOLOGY: Improve text definition
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=1)
    gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # 🔥 BILATERAL FILTER: Preserve edges while reducing noise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 🔥 ADAPTIVE THRESHOLD: Better for variable lighting
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 10
    )
    
    return thresh


# ─────────────────────────────────────────────
# ✂️ Smart Crop (reduce noise)
# ─────────────────────────────────────────────
def crop_relevant_region(img):
    h, w = img.shape[:2]

    # 🔥 Focus on middle-bottom (where price usually exists)
    crop = img[int(h * 0.5):h, int(w * 0.2):int(w * 0.8)]

    return crop


# ─────────────────────────────────────────────
# 🔍 OCR Price Extraction (IMPROVED)
# ─────────────────────────────────────────────
def ocr_price_details_fallback(image_bytes) -> PriceCandidate | None:
    """Extract a currency-aware price using OCR with multiple preprocessing strategies."""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            logger.warning("⚠️ Failed to decode image")
            return None

        h, w = img.shape[:2]

        # 🔥 Define multiple regions to search
        regions = [
            ("full_image", img),
            ("bottom_half", img[int(h*0.5):h, :]),
            ("bottom_third", img[int(h*0.65):h, :]),
            ("bottom_right", img[int(h*0.6):h, int(w*0.4):w]),
            ("center_bottom", img[int(h*0.5):h, int(w*0.2):int(w*0.8)]),
        ]

        # 🔥 Multiple preprocessing strategies
        preprocessing_strategies = [
            lambda img: _preprocess_strategy_1(img),  # CLAHE + Adaptive
            lambda img: _preprocess_strategy_2(img),  # Aggressive binarization
            lambda img: _preprocess_strategy_3(img),  # Light preprocessing
        ]

        for region_name, region in regions:
            if region.size == 0:
                continue
                
            for strat_idx, strategy in enumerate(preprocessing_strategies):
                try:
                    thresh = strategy(region)
                    
                    # 🔥 Try multiple Tesseract configs
                    configs = [
                        "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789₹-/",
                        "--oem 3 --psm 7",
                        "--oem 1 --psm 8",
                        "--psm 6"
                    ]
                    
                    configs = ["--oem 1 --psm 6", "--oem 3 --psm 6", *configs]

                    for config in configs:
                        text = pytesseract.image_to_string(thresh, config=config)
                        logger.info(f"🔍 OCR [{region_name}, strategy {strat_idx}]: {text[:100]}")
                        
                        price = _extract_price_details_from_text(text)
                        if price:
                            logger.info(f"💰 OCR SUCCESS: ₹{price} from {region_name}")
                            return price
                except Exception as e:
                    logger.debug(f"OCR attempt failed: {e}")
                    continue

        logger.warning("⚠️ OCR failed across all regions and strategies")
        return None

    except Exception as e:
        logger.error(f"❌ OCR error: {e}")
        return None


def ocr_price_fallback(image_bytes):
    """Backward-compatible OCR helper that returns the INR value only."""
    price = ocr_price_details_fallback(image_bytes)
    return round(price.amount_in_inr, 2) if price else None


def _preprocess_strategy_1(img):
    """CLAHE + Adaptive threshold (good for moderate lighting)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Upscale if needed
    h, w = gray.shape[:2]
    if w < 600:
        gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, 5)
    return thresh


def _preprocess_strategy_2(img):
    """Aggressive binarization (good for low contrast)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    h, w = gray.shape[:2]
    if w < 600:
        gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    
    # Denoise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Strong contrast
    gray = cv2.convertScaleAbs(gray, alpha=2.5, beta=50)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _preprocess_strategy_3(img):
    """Light preprocessing (good for high quality images)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    h, w = gray.shape[:2]
    if w < 400:
        gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh


def _extract_price_details_from_text(text) -> PriceCandidate | None:
    return detect_price_from_text(text, source="ocr")


def _extract_price_from_text(text):
    """Extract price from OCR text with flexible patterns."""
    price = _extract_price_details_from_text(text)
    return round(price.amount_in_inr, 2) if price else None

    if not text:
        return None
    
    # 🔥 More flexible patterns
    patterns = [
        r"price[:\s-]*[₹Rs]*\s*([0-9]+)",
        r"[₹Rs]\s*([0-9]{2,5})",
        r"Rs[:\s.-]*([0-9]{2,5})",
        r"(^|\s)([0-9]{2,5})\s*/-",
        r"(^|\s)([0-9]{2,5})\s*$",
        r"\b([0-9]{3,4})\b",  # Just 3-4 digit numbers
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            # Handle different tuple structures from groups
            price_str = match[-1] if isinstance(match, tuple) else match
            try:
                price = int(price_str)
                # 🔥 Expanded price range
                if 50 <= price <= 5000:
                    return price
            except (ValueError, IndexError):
                continue
    
    return None

# ─────────────────────────────────────────────
# 🤖 Extract price from BACK cover
# ─────────────────────────────────────────────

def extract_price_details_from_cover(image_bytes) -> PriceCandidate | None:
    """Extract a currency-aware printed price from a book cover using Gemini."""
    import base64, requests, os, json, logging, time
    import cv2
    import numpy as np
    from typing import Any

    logger = logging.getLogger(__name__)
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        logger.warning("GEMINI_API_KEY not set; skipping AI cover price extraction")
        return None

    # 🔥 Convert bytes → image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        logger.warning("⚠️ Failed to decode image")
        return None

    h, w = img.shape[:2]

    # 🔥 Crop important regions
    crops = [
        img,  # full image
        img[int(h*0.6):h, int(w*0.5):w],  # bottom-right
        img[int(h*0.6):h, :],  # bottom full
        img[:, int(w*0.5):w]   # right side
    ]

    # 🔥 Build request parts safely
    parts: list[dict[str, Any]] = [{
        "text": """
You are analyzing a book back cover.

The printed price can be in INR, USD, EUR, GBP, CAD, AUD, SGD, AED, JPY,
or another clearly printed currency. Keep the original currency in the JSON.

The price is usually:
- near barcode
- in small font
- at bottom areas
- marked with ₹ or Rs.

Look at ALL provided images carefully (zoomed + full).

Find the printed price and preserve the visible currency.

Ignore:
- ISBN numbers
- years (like 2011, 2023)
- random numbers that aren't prices

Return ONLY JSON:
{
  "price": number or null,
  "currency": "INR, USD, EUR, GBP, CAD, AUD, SGD, AED, JPY, or null",
  "evidence": "short visible text used, or null"
}

Example:
{
  "price": 19.99,
  "currency": "USD",
  "evidence": "US $19.99"
}
"""
    }]

    for crop in crops:
        _, buffer = cv2.imencode(".jpg", crop)
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(buffer).decode()
            }
        })

    payload = {
        "contents": [{
            "parts": parts
        }]
    }

    # 🔥 RETRY LOGIC with exponential backoff
    max_retries = 3
    base_delay = 2
    
    for attempt in range(max_retries):
        try:
            res = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                params={"key": api_key},
                json=payload,
                timeout=30
            )

            logger.info(f"🌐 Status Code: {res.status_code} (attempt {attempt+1})")

            # 🔥 Handle rate limiting / service unavailable
            if res.status_code in [429, 503, 500]:
                if attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(f"⚠️ API rate limited/unavailable. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.error(f"❌ API failed after {max_retries} attempts")
                    return None

            data = res.json()

            # 🔥 SAFE API CHECK FIRST
            if "candidates" not in data:
                if "error" in data:
                    logger.error(f"❌ Gemini API error: {data['error']}")
                else:
                    logger.error(f"❌ Unexpected API response: {data}")
                return None

            # 🔥 SAFE EXTRACTION
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                logger.error(f"❌ Unexpected response format: {data}")
                return None

            # 🔥 Clean markdown
            if text.startswith("```"):
                text = "\n".join(text.splitlines()[1:-1])

            logger.debug(f"🧪 AI PRICE RAW: {text}")

            # 🔥 Parse JSON safely
            try:
                parsed = json.loads(text)
            except Exception as e:
                logger.error(f"❌ Failed to parse AI JSON response: {e}")
                logger.debug(f"Raw text: {text}")
                return None

            price = price_from_structured_data(parsed, source="cover_ai")

            if price:
                logger.info(
                    "AI cover price detected: %s %.2f => INR %.2f",
                    price.currency,
                    price.amount,
                    price.amount_in_inr,
                )
                return price

            fallback_price = detect_price_from_text(text, source="cover_ai_text")
            if fallback_price:
                return fallback_price

            logger.warning("AI could not detect a valid printed price")

            return None

        except requests.Timeout:
            logger.warning(f"⚠️ Request timeout (attempt {attempt+1})")
            if attempt < max_retries - 1:
                time.sleep(base_delay * (2 ** attempt))
                continue
        except Exception as e:
            logger.error(f"❌ AI price extraction error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(base_delay)
                continue
    
    logger.error(f"❌ AI price extraction failed after {max_retries} attempts")
    return None

# ─────────────────────────────────────────────
# 🔄 MAIN PIPELINE
# ─────────────────────────────────────────────
def extract_price_from_cover(image_bytes):
    """Backward-compatible AI cover helper that returns the INR value only."""
    price = extract_price_details_from_cover(image_bytes)
    return round(price.amount_in_inr, 2) if price else None


def get_metadata(image_data=None, isbn=None):

    logger.info("🔍 Starting metadata pipeline")

    if not image_data or len(image_data) < 2:
        logger.error("❌ Not enough images for metadata extraction")
        return None

    front_cover = image_data[0]["bytes"]
    back_cover = image_data[-1]["bytes"]

    # ─────────────────────────────
    # 1. ISBN FLOW
    # ─────────────────────────────
    if isbn:
        normalized = normalize_isbn(isbn)
        logger.info(f"📘 Using ISBN: {normalized}")

        metadata = fetch_book_metadata(normalized)

        if metadata:
            logger.info("Metadata found via ISBN")
            return metadata
            logger.info("✅ Metadata found via ISBN")

            # 🔥 If price missing → extract from cover
            if not metadata.get("base_price"):
                logger.warning("⚠️ API price missing → extracting from cover")
                price = extract_price_from_cover(back_cover)
                metadata["base_price"] = price

            return metadata

        logger.warning("⚠️ ISBN failed → switching to AI")

    # ─────────────────────────────
    # 2. AI FALLBACK
    # ─────────────────────────────
    logger.info("🤖 Using AI for metadata")

    ai_meta = extract_metadata_ai(front_cover, back_cover)

    if ai_meta:
        return {
            "isbn": ai_meta.get("isbn"),
            "title": ai_meta.get("title"),
            "author": ai_meta.get("author"),
            "publisher": ai_meta.get("publisher"),
            "base_price": ai_meta.get("estimated_price"),
            "confidence": ai_meta.get("confidence", 0.0),
        }

    logger.error("❌ Metadata pipeline failed")
    return None
