# BookWorth - AI-Powered Book Resale Backend

A Flask backend that accepts ordered book images, extracts book metadata and printed price, analyzes page condition with Gemini, and returns a resale price estimate.

## Quick Start

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`.

## Environment

Create `.env` with:

```text
GEMINI_API_KEY=your_key_here
PORT=5000
FLASK_DEBUG=false
```

Optional currency-rate override:

```text
CURRENCY_RATES_INR={"USD":83,"EUR":90,"GBP":105}
```

## Upload Order

For the non-ISBN flow, upload 7 images in order:

1. Front cover
2. Five inner page photos
3. Back cover

The back cover is used for printed price extraction. The inner pages are used for condition scoring.

## API

`POST /analyze`

Request: `multipart/form-data`

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `images` | files | Yes | PNG, JPG, JPEG, WEBP, or GIF |
| `isbn` | text | No | Used for metadata lookup first |

Successful response includes:

```json
{
  "metadata": {
    "title": "Example Book",
    "author": "Example Author",
    "publisher": "Example Publisher",
    "base_price": 1659.17,
    "price_details": {
      "amount": 19.99,
      "currency": "USD",
      "amount_in_inr": 1659.17,
      "source": "cover_ai"
    }
  },
  "condition": {
    "score": 0.8,
    "confidence": 0.9,
    "issues": []
  },
  "pricing": {
    "base_price": 1659.17,
    "initial_resale_discount_percent": 30,
    "resale_base_after_30_percent": 1161.42,
    "condition_multiplier": 0.785,
    "condition_discount_percent": 21.5,
    "final_price": 911.71
  },
  "final_price": 911.71,
  "images_analyzed": 7,
  "flow": "no_isbn"
}
```

## Price Extraction

Price detection first asks Gemini to read the printed price from the back-cover image. OCR is used only if AI extraction fails. Common printed currency labels and symbols are supported, including INR, USD, EUR, GBP, CAD, AUD, SGD, AED, and JPY. Foreign prices are converted to INR using deterministic local rates from `price_utils.py`, with optional overrides via `CURRENCY_RATES_INR`.

## Pricing Formula

The pricing engine now follows the requested order:

```text
resale_base = original_printed_price_in_inr * 0.70
condition_multiplier = confidence_weighted_condition_score
final_price = resale_base * condition_multiplier
```

The engine also applies a modest minimum price capped by the 30% resale baseline so very cheap books are not priced above their discounted baseline.

## Tests

```bash
venv\Scripts\python.exe -m unittest discover -s tests
```
