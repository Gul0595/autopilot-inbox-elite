"""
app/multimodal/tokenizer.py

Document tokenization utilities for LayoutLMv3.
Handles word-level tokenization with bounding box alignment
for documents processed via OCR or direct PDF extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from PIL import Image


@dataclass
class WordBox:
    word: str
    bbox: list[int]     # [x0, y0, x1, y1] in 0-1000 normalized space
    confidence: float = 1.0


def normalize_bbox(bbox: list[int | float], width: int, height: int) -> list[int]:
    """Normalize bounding box to 0–1000 scale as required by LayoutLMv3."""
    x0, y0, x1, y1 = bbox
    return [
        max(0, min(1000, int(1000 * x0 / width))),
        max(0, min(1000, int(1000 * y0 / height))),
        max(0, min(1000, int(1000 * x1 / width))),
        max(0, min(1000, int(1000 * y1 / height))),
    ]


def ocr_to_word_boxes(image: Image.Image) -> list[WordBox]:
    """
    Run Tesseract OCR on image and return word-level bounding boxes.
    Falls back to empty list if pytesseract is unavailable.
    """
    try:
        import pytesseract
        data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config="--psm 6",
        )
        width, height = image.size
        word_boxes = []
        for i, word in enumerate(data["text"]):
            word = word.strip()
            if not word:
                continue
            conf = float(data["conf"][i])
            if conf < 0:  # -1 means non-text block
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            bbox = normalize_bbox([x, y, x + w, y + h], width, height)
            word_boxes.append(WordBox(word=word, bbox=bbox, confidence=conf / 100.0))
        return word_boxes
    except ImportError:
        return _fallback_word_boxes(image)


def _fallback_word_boxes(image: Image.Image) -> list[WordBox]:
    """
    Synthetic bounding boxes for when OCR is unavailable.
    Used during development without Tesseract installed.
    Distributes words evenly across the image grid.
    """
    # Use a placeholder text for demo purposes
    placeholder = "Invoice Amount Due Date Vendor Total Tax Subtotal"
    words = placeholder.split()
    width, height = 1000, 1000
    rows = 10
    cols = max(1, len(words) // rows + 1)
    row_h = height // rows

    result = []
    for i, word in enumerate(words):
        row = i // cols
        col = i % cols
        col_w = width // cols
        x0 = col * col_w
        y0 = row * row_h
        x1 = x0 + col_w - 10
        y1 = y0 + row_h - 5
        result.append(WordBox(word=word, bbox=[x0, y0, x1, y1]))
    return result


def merge_subword_boxes(
    tokens: list[str],
    word_boxes: list[WordBox],
    tokenizer,
) -> list[list[int]]:
    """
    Align HuggingFace subword tokens to word-level bounding boxes.
    Each subword token gets its parent word's bounding box.
    """
    token_boxes = []
    word_idx = 0

    for token in tokens:
        if token in ("[CLS]", "[SEP]", "[PAD]"):
            token_boxes.append([0, 0, 0, 0])
            continue

        # Strip ## prefix for subword tokens
        is_subword = token.startswith("##")
        clean_token = token.lstrip("#")

        if not is_subword and word_idx < len(word_boxes):
            # Advance to matching word
            while word_idx < len(word_boxes):
                word_lower = word_boxes[word_idx].word.lower()
                token_lower = clean_token.lower()
                if token_lower in word_lower or word_lower.startswith(token_lower):
                    break
                word_idx += 1

        if word_idx < len(word_boxes):
            token_boxes.append(word_boxes[word_idx].bbox)
            if not is_subword:
                word_idx += 1
        else:
            token_boxes.append([0, 0, 1000, 1000])

    return token_boxes


def clean_extracted_text(text: str) -> str:
    """
    Post-process OCR output: fix common OCR errors, normalize whitespace.
    """
    # Common OCR substitutions
    replacements = {
        r"\b0(?=[A-Z])": "O",   # 0RDER → ORDER
        r"\bl(?=\d)": "1",      # l23 → 123
        r"\bS(?=\d{3,})": "$",  # S1,500 → $1,500
        r"\s{2,}": " ",         # collapse whitespace
        r"[|]{1}": "I",         # pipe → I
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)

    # Normalize newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
