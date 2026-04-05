"""
LayoutLMv3-based multimodal document processor.
Updated for latest Transformers (no deprecated FeatureExtractor).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from PIL import Image
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
)

# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def normalize(self, width: int, height: int) -> list[int]:
        return [
            int(1000 * self.x0 / width),
            int(1000 * self.y0 / height),
            int(1000 * self.x1 / width),
            int(1000 * self.y1 / height),
        ]


@dataclass
class DocumentField:
    label: str
    value: str
    confidence: float
    bbox: Optional[BoundingBox] = None


@dataclass
class ExtractedDocument:
    vendor: Optional[str] = None
    total_amount: Optional[float] = None
    currency: str = "USD"
    due_date: Optional[str] = None
    invoice_number: Optional[str] = None
    line_items: list[dict] = field(default_factory=list)

    doc_type: str = "unknown"
    confidence: float = 0.0
    fields: list[DocumentField] = field(default_factory=list)
    raw_text: str = ""

    is_duplicate: bool = False
    ocr_quality: float = 1.0


# ─── Labels ──────────────────────────────────────────────────────────────────

LABEL_LIST = [
    "O",
    "B-VENDOR", "I-VENDOR", "E-VENDOR",
    "B-TOTAL", "I-TOTAL", "E-TOTAL",
    "B-DATE", "I-DATE", "E-DATE",
    "B-INVNUM", "I-INVNUM", "E-INVNUM",
]

LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


# ─── Processor ───────────────────────────────────────────────────────────────

class LayoutLMDocumentProcessor:

    MODEL_ID = "models/layoutlmv3-base"
    FINETUNED_PATH = "models/layoutlm_finetuned"

    def __init__(self, use_finetuned: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"LayoutLMv3 → {self.device}")

        model_path = self.FINETUNED_PATH if (
            use_finetuned and Path(self.FINETUNED_PATH).exists()
        ) else self.MODEL_ID

        # ✅ FIX: Use Processor directly (no FeatureExtractor)
        self.processor = LayoutLMv3Processor.from_pretrained(self.MODEL_ID)

        self.model = LayoutLMv3ForTokenClassification.from_pretrained(
            model_path,
            num_labels=len(LABEL_LIST),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        ).to(self.device)

        self.model.eval()
        logger.info(f"Model loaded from: {model_path}")

    # ── Public API ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def process(self, image_bytes: bytes) -> ExtractedDocument:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self._extract(image)

    # ── Core pipeline ─────────────────────────────────────────────────────────

    def _extract(self, image: Image.Image) -> ExtractedDocument:
        try:
            encoding = self.processor(
                images=image,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=512,
            )

            encoding = {k: v.to(self.device) for k, v in encoding.items()}

            outputs = self.model(**encoding)
            logits = outputs.logits

            predictions = logits.argmax(-1).squeeze().tolist()
            scores = logits.softmax(-1).max(-1).values.squeeze().tolist()

            tokens = self.processor.tokenizer.convert_ids_to_tokens(
                encoding["input_ids"].squeeze().tolist()
            )

            doc = self._build_document(tokens, predictions, scores)

            doc.raw_text = " ".join(
                t for t in tokens if t not in ("[CLS]", "[SEP]", "[PAD]")
            )

            doc.ocr_quality = self._estimate_ocr_quality(doc.raw_text)

            return doc

        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return ExtractedDocument()

    # ── Build structured output ───────────────────────────────────────────────

    def _build_document(self, tokens, predictions, scores) -> ExtractedDocument:
        doc = ExtractedDocument()

        for token, pred_id, score in zip(tokens, predictions, scores):
            label = ID2LABEL.get(pred_id, "O")

            if "VENDOR" in label and not doc.vendor:
                doc.vendor = token

            if "TOTAL" in label and not doc.total_amount:
                doc.total_amount = self._parse_amount(token)

            if "DATE" in label and not doc.due_date:
                doc.due_date = token

            if "INVNUM" in label and not doc.invoice_number:
                doc.invoice_number = token

        doc.doc_type = self._classify_doc_type(doc)
        return doc

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_amount(raw: str) -> Optional[float]:
        cleaned = re.sub(r"[^\d.]", "", raw)
        try:
            return float(cleaned)
        except:
            return None

    @staticmethod
    def _classify_doc_type(doc: ExtractedDocument) -> str:
        if doc.invoice_number:
            return "invoice"
        if doc.total_amount:
            return "receipt"
        return "other"

    @staticmethod
    def _estimate_ocr_quality(text: str) -> float:
        if not text:
            return 0.0
        return min(1.0, sum(c.isalpha() for c in text) / len(text) * 2)