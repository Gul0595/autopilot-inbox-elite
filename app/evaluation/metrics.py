"""
app/evaluation/metrics.py

Evaluation metrics for all three components:
  1. Email classification (accuracy, F1, confusion matrix)
  2. Document extraction (field-level accuracy, character error rate)
  3. Reasoning correctness (insight precision/recall)
  4. End-to-end pipeline (action accuracy)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class ClassificationMetrics:
    task: str
    accuracy: float
    f1_macro: float
    f1_weighted: float
    precision: float
    recall: float
    per_class: dict = field(default_factory=dict)
    confusion_matrix: Optional[list] = None
    n_samples: int = 0


@dataclass
class ExtractionMetrics:
    field_accuracy: dict = field(default_factory=dict)   # field → accuracy
    overall_accuracy: float = 0.0
    character_error_rate: float = 0.0
    n_documents: int = 0


@dataclass
class ReasoningMetrics:
    insight_precision: float = 0.0
    insight_recall: float = 0.0
    insight_f1: float = 0.0
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    n_samples: int = 0


@dataclass
class PipelineMetrics:
    email_classification: Optional[ClassificationMetrics] = None
    document_extraction: Optional[ExtractionMetrics] = None
    reasoning: Optional[ReasoningMetrics] = None
    action_accuracy: float = 0.0
    end_to_end_latency_ms: float = 0.0


# ─── Evaluators ───────────────────────────────────────────────────────────────

class EmailClassificationEvaluator:
    def evaluate(
        self,
        y_true: list[str],
        y_pred: list[str],
        task: str,
        labels: Optional[list[str]] = None,
    ) -> ClassificationMetrics:
        """Compute full classification metrics."""
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)

        report = classification_report(
            y_true, y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            k: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"]}
            for k, v in report.items()
            if isinstance(v, dict) and k not in ("accuracy", "macro avg", "weighted avg")
        }

        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist() if labels else None

        return ClassificationMetrics(
            task=task,
            accuracy=accuracy,
            f1_macro=f1_macro,
            f1_weighted=f1_weighted,
            precision=precision,
            recall=recall,
            per_class=per_class,
            confusion_matrix=cm,
            n_samples=len(y_true),
        )

    def log_report(self, metrics: ClassificationMetrics):
        logger.info(f"\n{'─'*40}")
        logger.info(f"Task: {metrics.task} (n={metrics.n_samples})")
        logger.info(f"  Accuracy:    {metrics.accuracy:.4f}")
        logger.info(f"  F1 (macro):  {metrics.f1_macro:.4f}")
        logger.info(f"  F1 (wtd):    {metrics.f1_weighted:.4f}")
        logger.info(f"  Precision:   {metrics.precision:.4f}")
        logger.info(f"  Recall:      {metrics.recall:.4f}")
        logger.info("  Per-class:")
        for cls, m in metrics.per_class.items():
            logger.info(f"    {cls:20s}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")


class DocumentExtractionEvaluator:
    FIELDS = ["vendor", "total_amount", "due_date", "invoice_number", "currency"]

    def evaluate(
        self,
        ground_truth: list[dict],
        predictions: list[dict],
    ) -> ExtractionMetrics:
        """
        Compare predicted document fields against ground truth annotations.
        ground_truth: list of {"vendor": ..., "total_amount": ..., ...}
        predictions:  same structure, from LayoutLMDocumentProcessor
        """
        field_correct: dict[str, int] = {f: 0 for f in self.FIELDS}
        field_total: dict[str, int] = {f: 0 for f in self.FIELDS}
        char_errors = 0
        char_total = 0

        for gt, pred in zip(ground_truth, predictions):
            for field in self.FIELDS:
                gt_val = str(gt.get(field, "")).strip().lower()
                pred_val = str(pred.get(field, "")).strip().lower()

                if gt_val:
                    field_total[field] += 1
                    if field == "total_amount":
                        # Numeric comparison with 1% tolerance
                        try:
                            gt_num = float(gt_val.replace(",", ""))
                            pred_num = float(pred_val.replace(",", ""))
                            if abs(gt_num - pred_num) / max(gt_num, 1) < 0.01:
                                field_correct[field] += 1
                        except ValueError:
                            pass
                    else:
                        # String match (partial credit via CER)
                        if gt_val in pred_val or pred_val in gt_val:
                            field_correct[field] += 1
                        char_errors += self._edit_distance(gt_val, pred_val)
                        char_total += len(gt_val)

        field_accuracy = {
            f: field_correct[f] / max(field_total[f], 1)
            for f in self.FIELDS
        }
        overall = sum(field_accuracy.values()) / len(self.FIELDS)
        cer = char_errors / max(char_total, 1)

        return ExtractionMetrics(
            field_accuracy=field_accuracy,
            overall_accuracy=overall,
            character_error_rate=cer,
            n_documents=len(ground_truth),
        )

    def log_report(self, metrics: ExtractionMetrics):
        logger.info(f"\n{'─'*40}")
        logger.info(f"Document Extraction (n={metrics.n_documents})")
        logger.info(f"  Overall accuracy: {metrics.overall_accuracy:.4f}")
        logger.info(f"  Character Error Rate: {metrics.character_error_rate:.4f}")
        logger.info("  Per-field accuracy:")
        for field, acc in metrics.field_accuracy.items():
            logger.info(f"    {field:20s}: {acc:.3f}")

    @staticmethod
    def _edit_distance(s1: str, s2: str) -> int:
        m, n = len(s1), len(s2)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[:]
            dp[0] = i
            for j in range(1, n + 1):
                dp[j] = prev[j - 1] if s1[i-1] == s2[j-1] else 1 + min(prev[j], dp[j-1], prev[j-1])
        return dp[n]


class ReasoningEvaluator:
    def evaluate(
        self,
        ground_truth_insights: list[set[str]],
        predicted_insights: list[set[str]],
    ) -> ReasoningMetrics:
        """
        Evaluate insight detection.
        ground_truth_insights: list of sets of expected insight keys per sample
        predicted_insights: list of sets of predicted insight keys per sample
        """
        tp = fp = fn = 0
        for gt, pred in zip(ground_truth_insights, predicted_insights):
            tp += len(gt & pred)
            fp += len(pred - gt)
            fn += len(gt - pred)

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        fpr = fp / max(fp + len(ground_truth_insights), 1)
        fnr = fn / max(fn + tp, 1)

        return ReasoningMetrics(
            insight_precision=precision,
            insight_recall=recall,
            insight_f1=f1,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            n_samples=len(ground_truth_insights),
        )


def save_metrics(metrics: PipelineMetrics, output_path: str = "data/eval_results.json"):
    """Serialize metrics to JSON for dashboard display."""
    def _to_dict(obj):
        if hasattr(obj, "__dataclass_fields__"):
            return {k: _to_dict(v) for k, v in obj.__dict__.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_dict(i) for i in obj]
        return obj

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(_to_dict(metrics), indent=2))
    logger.info(f"Metrics saved to {output_path}")
