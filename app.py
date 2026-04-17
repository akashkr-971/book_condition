"""
app.py - Main Flask server for the AI-powered book resale backend.
"""

import logging
import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from ai_engine import analyze_book_condition
from engine import build_pricing_breakdown
from metadata import (
    estimate_price_from_ai,
    extract_price_details_from_cover,
    get_metadata,
    ocr_price_details_fallback,
)
from price_utils import PriceCandidate, build_price_candidate, coerce_price_to_inr


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif"}
REQUIRED_ORDERED_IMAGE_COUNT = 7


def allowed_file(filename: str | None) -> bool:
    if not filename:
        return False
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def read_images(files) -> list[dict]:
    return [
        {
            "bytes": file.read(),
            "mime_type": file.mimetype or "image/jpeg",
        }
        for file in files
    ]


def determine_base_price(back_cover_bytes: bytes, metadata: dict | None) -> PriceCandidate | None:
    """Find the best base price in INR, using AI first and OCR as fallback."""
    metadata = metadata or {}

    extractors = (
        ("cover_ai", lambda: extract_price_details_from_cover(back_cover_bytes)),
        ("ocr", lambda: ocr_price_details_fallback(back_cover_bytes)),
    )

    for source_name, extractor in extractors:
        logger.info("Trying %s price extraction", source_name)
        price = extractor()
        if price:
            return price

    metadata_price = coerce_price_to_inr(
        metadata.get("base_price") or metadata.get("estimated_price"),
        source="metadata_estimate",
    )
    if metadata_price:
        return metadata_price

    estimated = estimate_price_from_ai(metadata.get("title"), metadata.get("author"))
    if estimated:
        return build_price_candidate(estimated, "INR", source="ai_estimate", confidence=0.45)

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    logger.info("Request received at /analyze")

    files = request.files.getlist("images")
    isbn_input = request.form.get("isbn")

    if not files or all(file.filename == "" for file in files):
        return jsonify({"error": "No images provided"}), 400

    valid_files = [file for file in files if file and allowed_file(file.filename)]
    if not valid_files:
        return jsonify({"error": "Invalid image files"}), 400

    image_data = read_images(valid_files)
    logger.info("Processed %s images | ISBN: %s", len(image_data), isbn_input)

    metadata = get_metadata(image_data=image_data, isbn=isbn_input) if isbn_input else None
    flow = "isbn_success" if metadata else "isbn_failed" if isbn_input else "no_isbn"

    if flow in {"isbn_failed", "no_isbn"} and len(image_data) < REQUIRED_ORDERED_IMAGE_COUNT:
        return jsonify({
            "error": "Upload 7 images in order: front cover, 5 pages, back cover"
        }), 400

    front_cover = image_data[0]
    pages = image_data[1:6] if len(image_data) >= 6 else image_data
    back_cover = image_data[-1]

    if not metadata:
        metadata = get_metadata(image_data=[front_cover, back_cover], isbn=None)

    if not metadata:
        return jsonify({"error": "Could not extract book details. Please try again."}), 400

    price_details = determine_base_price(back_cover["bytes"], metadata)
    if not price_details:
        return jsonify({"error": "Could not determine book price"}), 400

    base_price = round(price_details.amount_in_inr, 2)
    metadata["base_price"] = base_price
    metadata["price_details"] = price_details.to_dict()

    confidence_meta = metadata.get("confidence", 1)
    if isinstance(confidence_meta, (int, float)) and confidence_meta < 0.5:
        logger.warning("Low AI metadata confidence: %.2f", confidence_meta)

    ai_result = analyze_book_condition(pages)
    condition = ai_result.get("condition", {})
    score = condition.get("score")
    confidence = condition.get("confidence")

    pricing = build_pricing_breakdown(score, confidence, base_price)
    final_price = pricing["final_price"]

    logger.info(
        "Pricing complete: base INR %.2f, final INR %.2f, flow=%s",
        base_price,
        final_price,
        flow,
    )

    return jsonify({
        "metadata": metadata,
        "condition": condition,
        "feedback": ai_result.get("feedback", ""),
        "base_price": base_price,
        "price_details": price_details.to_dict(),
        "pricing": pricing,
        "final_price": final_price,
        "images_analyzed": len(image_data),
        "flow": flow,
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Upload too large. Max 20MB"}), 413


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
