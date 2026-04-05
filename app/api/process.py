"""
app/api/process.py
POST /api/v1/process/ — main email processing endpoint
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import BaseModel

from app.agents.elite_agent import IncomingEmail

router = APIRouter()


class ProcessResponse(BaseModel):
    request_id: str
    status: str
    latency_ms: float
    summary: str
    classified_email: Optional[dict] = None
    extracted_document: Optional[dict] = None
    reasoning_result: Optional[dict] = None
    generated_reply: Optional[str] = None
    draft_subject: Optional[str] = None
    actions: list[dict] = []


def _dataclass_to_dict(obj) -> dict:
    """Recursively convert dataclasses to dicts for JSON serialization."""
    import dataclasses
    if dataclasses.is_dataclass(obj):
        return {k: _dataclass_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, list):
        return [_dataclass_to_dict(i) for i in obj]
    if isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    return obj


@router.post("/", response_model=ProcessResponse)
async def process_email(
    request: Request,
    subject: str = Form(...),
    body: str = Form(...),
    sender: str = Form(default=""),
    thread_id: Optional[str] = Form(default=None),
    attachment: Optional[UploadFile] = File(default=None),
):
    """
    Process an incoming email with optional attachment.

    Returns full pipeline output including:
    - Email classification (intent, priority, actionability, sentiment)
    - Document extraction (if attachment provided)
    - Cross-modal reasoning insights
    - Recommended and executed actions
    - Generated reply (if applicable)
    """
    services = request.app.state.services
    agent = services["agent"]

    # Read attachment bytes if provided
    attachment_bytes = None
    attachment_name = None
    if attachment and attachment.filename:
        attachment_bytes = await attachment.read()
        attachment_name = attachment.filename

    incoming = IncomingEmail(
        subject=subject,
        body=body,
        sender=sender,
        thread_id=thread_id,
        attachment_bytes=attachment_bytes,
        attachment_name=attachment_name,
    )

    result = await agent.process(incoming)

    # Store in vector memory
    vector_store = services["vector_store"]
    vector_store.add(
        text=f"Subject: {subject}\n\n{body}",
        metadata={
            "intent": result.classified_email.intent if result.classified_email else "unknown",
            "priority": result.classified_email.priority if result.classified_email else "unknown",
            "status": result.status,
            "sender": sender,
        },
        source="email",
    )

    # Build response dict
    response_dict = {
        "request_id": result.request_id,
        "status": result.status,
        "latency_ms": result.latency_ms,
        "summary": result.summary,
        "generated_reply": result.generated_reply,
        "draft_subject": result.draft_subject,
        "actions": [_dataclass_to_dict(a) for a in result.actions],
    }

    if result.classified_email:
        ce = result.classified_email
        response_dict["classified_email"] = {
            "intent": ce.intent,
            "priority": ce.priority,
            "actionability": ce.actionability,
            "actionability_score": ce.actionability_score,
            "priority_score": ce.priority_score,
            "sentiment": ce.sentiment,
            "sentiment_score": ce.sentiment_score,
            "summary": ce.summary,
            "overall_confidence": ce.overall_confidence,
            "intent_scores": ce.intent_scores,
            "entities": {
                "deadline": ce.entities.deadline,
                "amount": ce.entities.amount,
                "currency": ce.entities.currency,
                "sender_role": ce.entities.sender_role,
                "project": ce.entities.project,
                "mentioned_people": ce.entities.mentioned_people,
            },
        }

    if result.extracted_document:
        doc = result.extracted_document
        response_dict["extracted_document"] = {
            "doc_type": doc.doc_type,
            "vendor": doc.vendor,
            "total_amount": doc.total_amount,
            "currency": doc.currency,
            "due_date": doc.due_date,
            "invoice_number": doc.invoice_number,
            "line_items": doc.line_items,
            "confidence": doc.confidence,
            "ocr_quality": doc.ocr_quality,
            "is_duplicate": doc.is_duplicate,
            "fields": [_dataclass_to_dict(f) for f in doc.fields],
        }

    if result.reasoning_result:
        rr = result.reasoning_result
        response_dict["reasoning_result"] = {
            "risk_score": rr.risk_score,
            "auto_processable": rr.auto_processable,
            "recommended_actions": rr.recommended_actions,
            "reasoning_trace": rr.reasoning_trace,
            "insights": [
                {
                    "key": i.key,
                    "severity": i.severity,
                    "confidence": i.confidence,
                    "title": i.title,
                    "explanation": i.explanation,
                    "action_hint": i.action_hint,
                    "evidence": i.evidence,
                }
                for i in rr.insights
            ],
        }

    return ProcessResponse(**response_dict)


@router.post("/batch/")
async def process_batch(request: Request, emails: list[dict]):
    """
    Process multiple emails in sequence.
    Each email: {subject, body, sender, thread_id}
    """
    services = request.app.state.services
    agent = services["agent"]

    results = []
    for email_data in emails[:20]:  # cap at 20
        incoming = IncomingEmail(
            subject=email_data.get("subject", ""),
            body=email_data.get("body", ""),
            sender=email_data.get("sender", ""),
            thread_id=email_data.get("thread_id"),
        )
        result = await agent.process(incoming)
        results.append({
            "request_id": result.request_id,
            "status": result.status,
            "summary": result.summary,
            "latency_ms": result.latency_ms,
        })

    return {"processed": len(results), "results": results}
