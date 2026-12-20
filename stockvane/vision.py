"""Read a photo of a delivery note with an AI vision model.

Needs an Anthropic API key (set ANTHROPIC_API_KEY in Streamlit secrets).
Returns product lines that are then matched and checked like a CSV upload.
"""

from __future__ import annotations

import base64
import json
import re

import pandas as pd

MODEL = "claude-sonnet-5-5"
PROMPT = (
    "This is a photo of a supplier delivery note for a retail shop. Extract every product "
    "line. Reply with JSON only: a list of objects with keys \"product\" (the description as "
    "printed), \"barcode\" (if a barcode or item code is printed, else an empty string) and "
    "\"qty\" (the quantity delivered, as a number). Do not include totals or prices."
)


def read_delivery_photo(image: bytes, media_type: str, api_key: str) -> pd.DataFrame:
    import anthropic  # imported here so the app runs without it installed

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                         "data": base64.b64encode(image).decode()}},
            {"type": "text", "text": PROMPT},
        ]}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    match = re.search(r"\[.*\]", text, re.S)
    rows = json.loads(match.group(0) if match else text)
    df = pd.DataFrame(rows)
    return df.rename(columns={"product": "Product", "barcode": "Barcode", "qty": "Qty"})
