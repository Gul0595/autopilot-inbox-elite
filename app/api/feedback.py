"""
app/api/feedback.py
POST /api/v1/feedback/ — human correction feedback endpoint
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.memory.feedback_loop import FeedbackRecord

router = APIRouter()


class FeedbackRequest(BaseModel):
    email_id: str
    email_text: str
    original_intent: str
    corrected_intent: str
    original_priority: str
    corrected_priority: str
    original_actions: list[str] = []
    corrected_actions: list[str] = []
    agent_notes: str = ""


class FeedbackResponse(BaseModel):
    accepted: bool
    intent_corrected: bool
    priority_corrected: bool
    actions_corrected: bool
    lesson: str
    feedback_stats: dict


@router.post("/", response_model=FeedbackResponse)
async def submit_feedback(request: Request, payload: FeedbackRequest):
    """
    Submit human correction feedback to the learning loop.

    Corrections are immediately applied to heuristic weights.
    A retraining signal is written after every 50 corrections.
    """
    services = request.app.state.services
    feedback_loop = services["feedback_loop"]

    record = FeedbackRecord(
        email_id=payload.email_id,
        original_intent=payload.original_intent,
        corrected_intent=payload.corrected_intent,
        original_priority=payload.original_priority,
        corrected_priority=payload.corrected_priority,
        original_actions=payload.original_actions,
        corrected_actions=payload.corrected_actions,
        agent_notes=payload.agent_notes,
    )

    signal = feedback_loop.record_feedback(payload.email_text, record)
    stats = feedback_loop.stats()

    return FeedbackResponse(
        accepted=True,
        intent_corrected=signal.intent_corrected,
        priority_corrected=signal.priority_corrected,
        actions_corrected=signal.actions_corrected,
        lesson=signal.lesson or "No corrections detected",
        feedback_stats=stats,
    )


@router.get("/stats/")
async def get_feedback_stats(request: Request):
    """Return current feedback loop statistics."""
    services = request.app.state.services
    return services["feedback_loop"].stats()
