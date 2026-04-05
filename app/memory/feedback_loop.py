"""
app/memory/feedback_loop.py

Feedback Loop — closes the learning cycle.

When a human agent corrects the system's decision:
  1. Store the correction in the vector store with high weight
  2. Log to MongoDB for offline retraining
  3. Update local heuristic weights immediately (online learning)
  4. Trigger retraining job if error rate exceeds threshold
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from app.memory.vector_store import VectorStore


# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class FeedbackRecord:
    email_id: str
    original_intent: str
    corrected_intent: str
    original_priority: str
    corrected_priority: str
    original_actions: list[str]
    corrected_actions: list[str]
    agent_notes: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class LearningSignal:
    """Summary of what the system learned from this feedback."""
    intent_corrected: bool = False
    priority_corrected: bool = False
    actions_corrected: bool = False
    lesson: str = ""


# ─── Feedback Loop ────────────────────────────────────────────────────────────

class FeedbackLoop:
    """
    Online learning loop that adjusts behavior based on human corrections.
    Corrections are immediately reflected in heuristic weights.
    Full model retraining is batched for offline jobs.
    """

    CORRECTIONS_PATH = Path("data/corrections.jsonl")
    RETRAIN_THRESHOLD = 50          # retrain after N corrections
    ERROR_RATE_THRESHOLD = 0.15     # trigger alert if error rate > 15%

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.CORRECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Online heuristic weights (adjustable without retraining)
        self._intent_corrections: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )  # original_intent → corrected_intent → count

        self._priority_corrections: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Stats
        self._total_feedback = 0
        self._total_corrections = 0

        self._load_history()

    # ── Public API ────────────────────────────────────────────────────────────

    def record_feedback(
        self,
        email_text: str,
        feedback: FeedbackRecord,
    ) -> LearningSignal:
        """
        Process human correction feedback.
        Returns a LearningSignal describing what changed.
        """
        signal = LearningSignal()
        self._total_feedback += 1

        # Check for corrections
        if feedback.original_intent != feedback.corrected_intent:
            signal.intent_corrected = True
            self._intent_corrections[feedback.original_intent][feedback.corrected_intent] += 1
            self._total_corrections += 1
            signal.lesson += (
                f"Intent '{feedback.original_intent}' → '{feedback.corrected_intent}'. "
            )

        if feedback.original_priority != feedback.corrected_priority:
            signal.priority_corrected = True
            self._priority_corrections[feedback.original_priority][feedback.corrected_priority] += 1
            signal.lesson += (
                f"Priority '{feedback.original_priority}' → '{feedback.corrected_priority}'. "
            )

        if set(feedback.original_actions) != set(feedback.corrected_actions):
            signal.actions_corrected = True
            signal.lesson += "Action set corrected. "

        # Store corrected email in vector store with HIGH weight metadata
        if any([signal.intent_corrected, signal.priority_corrected, signal.actions_corrected]):
            self.vector_store.add(
                text=email_text,
                metadata={
                    "type": "correction",
                    "intent": feedback.corrected_intent,
                    "priority": feedback.corrected_priority,
                    "weight": 3.0,  # higher influence in retrieval
                },
                source="feedback",
            )

        # Persist to disk (for offline retraining)
        self._persist(feedback)

        # Check if retraining should be triggered
        if self._total_corrections >= self.RETRAIN_THRESHOLD:
            self._maybe_trigger_retrain()

        error_rate = self._total_corrections / max(1, self._total_feedback)
        if error_rate > self.ERROR_RATE_THRESHOLD:
            logger.warning(
                f"High error rate: {error_rate:.1%} — "
                f"({self._total_corrections}/{self._total_feedback} corrections)"
            )

        logger.info(
            f"Feedback recorded: {signal.lesson or 'No corrections'} | "
            f"Error rate: {self._total_corrections}/{self._total_feedback}"
        )
        return signal

    def get_intent_suggestion(self, predicted_intent: str) -> Optional[str]:
        """
        If this intent has been frequently corrected to another,
        return the more likely intent.
        """
        corrections = self._intent_corrections.get(predicted_intent, {})
        if not corrections:
            return None
        most_common = max(corrections, key=corrections.get)
        total = sum(corrections.values())
        if corrections[most_common] / total > 0.6:  # >60% correction rate
            return most_common
        return None

    def stats(self) -> dict:
        error_rate = self._total_corrections / max(1, self._total_feedback)
        return {
            "total_feedback": self._total_feedback,
            "total_corrections": self._total_corrections,
            "error_rate": round(error_rate, 4),
            "intent_correction_patterns": dict(self._intent_corrections),
            "priority_correction_patterns": dict(self._priority_corrections),
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _persist(self, feedback: FeedbackRecord):
        record = {
            "email_id": feedback.email_id,
            "original_intent": feedback.original_intent,
            "corrected_intent": feedback.corrected_intent,
            "original_priority": feedback.original_priority,
            "corrected_priority": feedback.corrected_priority,
            "original_actions": feedback.original_actions,
            "corrected_actions": feedback.corrected_actions,
            "agent_notes": feedback.agent_notes,
            "timestamp": feedback.timestamp,
        }
        with open(self.CORRECTIONS_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _load_history(self):
        if not self.CORRECTIONS_PATH.exists():
            return
        with open(self.CORRECTIONS_PATH) as f:
            for line in f:
                try:
                    r = json.loads(line.strip())
                    self._total_feedback += 1
                    if r["original_intent"] != r["corrected_intent"]:
                        self._intent_corrections[r["original_intent"]][r["corrected_intent"]] += 1
                        self._total_corrections += 1
                    if r["original_priority"] != r["corrected_priority"]:
                        self._priority_corrections[r["original_priority"]][r["corrected_priority"]] += 1
                except Exception:
                    pass
        if self._total_feedback:
            logger.info(f"FeedbackLoop: loaded {self._total_feedback} historical records")

    def _maybe_trigger_retrain(self):
        """Write a signal file that the training scheduler watches."""
        signal_path = Path("data/retrain_signal.json")
        signal_path.write_text(json.dumps({
            "triggered_at": time.time(),
            "corrections": self._total_corrections,
            "total_feedback": self._total_feedback,
        }))
        logger.warning(
            f"Retraining signal written — {self._total_corrections} corrections accumulated"
        )
        self._total_corrections = 0  # reset counter
