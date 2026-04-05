"""
app/agents/elite_agent.py

EliteAgent — the top-level orchestrator.
Receives a raw email + optional attachment bytes, runs the full pipeline,
executes actions, and returns a structured AgentResponse.

Pipeline:
  Email + Attachment
    → EmailClassifier      (DistilBERT)
    → LayoutLMDocumentProcessor (LayoutLMv3)
    → CrossModalReasoningEngine
    → ActionPlanner
    → ActionExecutor (services)
    → VectorStore (memory write)
    → AgentResponse
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from app.multimodal.layoutlm_model import LayoutLMDocumentProcessor, ExtractedDocument
from app.nlp.email_classifier import EmailClassifier, ClassifiedEmail
from app.reasoning.cross_modal_reasoning import CrossModalReasoningEngine, ReasoningResult
from app.services.gmail_service import GmailService
from app.services.calendar_service import CalendarService
from app.services.task_service import TaskService


# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class IncomingEmail:
    subject: str
    body: str
    sender: str
    thread_id: Optional[str] = None
    attachment_bytes: Optional[bytes] = None
    attachment_name: Optional[str] = None
    received_at: Optional[str] = None


@dataclass
class ActionRecord:
    action_type: str        # CREATE_TASK | CREATE_CALENDAR_EVENT | GENERATE_REPLY | etc.
    status: str             # success | failed | skipped
    detail: str = ""
    external_id: Optional[str] = None  # Task ID / event ID from external service


@dataclass
class AgentResponse:
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    latency_ms: float = 0.0

    # Pipeline outputs
    classified_email: Optional[ClassifiedEmail] = None
    extracted_document: Optional[ExtractedDocument] = None
    reasoning_result: Optional[ReasoningResult] = None

    # Generated outputs
    generated_reply: Optional[str] = None
    draft_subject: Optional[str] = None

    # Actions taken
    actions: list[ActionRecord] = field(default_factory=list)

    # Final verdict
    status: str = "processed"   # processed | needs_review | blocked
    summary: str = ""

    def add_action(self, action_type: str, status: str, detail: str = "", external_id: str = ""):
        self.actions.append(ActionRecord(action_type, status, detail, external_id or None))


# ─── Agent ────────────────────────────────────────────────────────────────────

class EliteAgent:
    """
    Orchestrates the full Autopilot Inbox pipeline.
    Thread-safe; designed for concurrent FastAPI requests.
    """

    def __init__(
        self,
        doc_processor: LayoutLMDocumentProcessor,
        email_classifier: EmailClassifier,
        reasoning_engine: CrossModalReasoningEngine,
        gmail: Optional[GmailService] = None,
        calendar: Optional[CalendarService] = None,
        tasks: Optional[TaskService] = None,
    ):
        self.doc_processor = doc_processor
        self.email_classifier = email_classifier
        self.reasoning_engine = reasoning_engine
        self.gmail = gmail or GmailService()
        self.calendar = calendar or CalendarService()
        self.tasks = tasks or TaskService()

        # Optional: Qwen3 / local LLM for reply generation
        self._llm = self._init_llm()

    # ── Public API ────────────────────────────────────────────────────────────

    async def process(self, incoming: IncomingEmail) -> AgentResponse:
        t0 = time.perf_counter()
        response = AgentResponse()
        logger.info(f"[{response.request_id}] Processing: '{incoming.subject[:60]}'")

        try:
            # ── Stage 1: Email classification ─────────────────────────────────
            classified = self.email_classifier.classify(
                subject=incoming.subject,
                body=incoming.body,
                sender=incoming.sender,
                thread_id=incoming.thread_id,
            )
            response.classified_email = classified
            logger.debug(
                f"[{response.request_id}] Classified: intent={classified.intent} "
                f"priority={classified.priority} actionability={classified.actionability}"
            )

            # ── Stage 2: Document processing ──────────────────────────────────
            doc: Optional[ExtractedDocument] = None
            if incoming.attachment_bytes:
                attachment_name = (incoming.attachment_name or "").lower()
                if attachment_name.endswith(".pdf"):
                    import tempfile, os
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                        f.write(incoming.attachment_bytes)
                        tmp_path = f.name
                    doc = self.doc_processor.process_pdf(tmp_path)
                    os.unlink(tmp_path)
                else:
                    doc = self.doc_processor.process(incoming.attachment_bytes)
                response.extracted_document = doc
                logger.debug(
                    f"[{response.request_id}] Document: type={doc.doc_type} "
                    f"amount={doc.total_amount} vendor={doc.vendor}"
                )

            # ── Stage 3: Cross-modal reasoning ────────────────────────────────
            reasoning = self.reasoning_engine.reason(classified, doc)
            response.reasoning_result = reasoning

            # ── Stage 4: Determine status ─────────────────────────────────────
            if reasoning.critical_count > 0:
                response.status = "blocked" if "duplicate_invoice" in {
                    i.key for i in reasoning.insights
                } else "needs_review"
            elif reasoning.warning_count > 2:
                response.status = "needs_review"
            else:
                response.status = "processed"

            # ── Stage 5: Execute actions ───────────────────────────────────────
            await self._execute_actions(incoming, classified, doc, reasoning, response)

            # ── Stage 6: Generate reply ────────────────────────────────────────
            if "GENERATE_REPLY" in reasoning.recommended_actions or classified.priority == "urgent":
                reply, subject = await self._generate_reply(incoming, classified, reasoning)
                response.generated_reply = reply
                response.draft_subject = subject

            # ── Stage 7: Build summary ────────────────────────────────────────
            response.summary = self._build_summary(classified, doc, reasoning, response)

        except Exception as e:
            logger.exception(f"[{response.request_id}] Pipeline failed: {e}")
            response.status = "needs_review"
            response.summary = f"Processing error: {str(e)}"

        response.latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[{response.request_id}] Done in {response.latency_ms:.0f}ms "
            f"— status={response.status}"
        )
        return response

    # ── Action execution ──────────────────────────────────────────────────────

    async def _execute_actions(
        self,
        incoming: IncomingEmail,
        classified: ClassifiedEmail,
        doc: Optional[ExtractedDocument],
        reasoning: ReasoningResult,
        response: AgentResponse,
    ):
        tasks_to_run = reasoning.recommended_actions

        for action in tasks_to_run:
            try:
                if action == "CREATE_CALENDAR_EVENT":
                    event_id = await self.calendar.create_event(
                        title=incoming.subject,
                        date_str=classified.entities.deadline,
                        attendees=[incoming.sender],
                        description=classified.summary,
                    )
                    response.add_action(action, "success", f"Event created: {event_id}", event_id)

                elif action == "CREATE_TASK":
                    task_id = await self.tasks.create_task(
                        title=f"[{classified.priority.upper()}] {incoming.subject}",
                        description=classified.summary,
                        due_date=classified.entities.deadline,
                        priority=classified.priority,
                        labels=[classified.intent],
                    )
                    response.add_action(action, "success", f"Task created: {task_id}", task_id)

                elif action == "SEND_ACKNOWLEDGMENT":
                    msg_id = await self.gmail.send_reply(
                        thread_id=incoming.thread_id or "",
                        to=incoming.sender,
                        subject=f"Re: {incoming.subject}",
                        body=(
                            "Thank you for your email. We've received your message "
                            "and will respond within 1 business day. "
                            "Your request has been escalated due to its urgency."
                        ),
                    )
                    response.add_action(action, "success", f"Ack sent: {msg_id}", msg_id)

                elif action == "REQUEST_ATTACHMENT":
                    msg_id = await self.gmail.send_reply(
                        thread_id=incoming.thread_id or "",
                        to=incoming.sender,
                        subject=f"Re: {incoming.subject}",
                        body=(
                            f"Hi,\n\nThank you for your email regarding '{incoming.subject}'. "
                            "We noticed the expected document was not attached. "
                            "Could you please resend with the attachment?\n\nBest regards"
                        ),
                    )
                    response.add_action(action, "success", f"Attachment request sent: {msg_id}")

                elif action == "BLOCK_PAYMENT":
                    response.add_action(
                        action, "success",
                        f"Invoice {doc.invoice_number if doc else 'unknown'} flagged as duplicate"
                    )

                elif action in ("FLAG_FOR_REVIEW", "VERIFY_SENDER", "ESCALATE"):
                    response.add_action(action, "success", f"Flagged for human review")

                elif action == "PROCESS_PAYMENT":
                    # In production: trigger AP workflow
                    response.add_action(action, "skipped", "AP workflow integration pending")

            except Exception as e:
                response.add_action(action, "failed", str(e))
                logger.error(f"Action {action} failed: {e}")

    # ── Reply generation ──────────────────────────────────────────────────────

    async def _generate_reply(
        self,
        incoming: IncomingEmail,
        classified: ClassifiedEmail,
        reasoning: ReasoningResult,
    ) -> tuple[str, str]:
        """Generate a context-aware reply using LLM or template fallback."""
        if self._llm:
            try:
                return await self._llm_reply(incoming, classified, reasoning)
            except Exception as e:
                logger.warning(f"LLM reply failed, using template: {e}")

        return self._template_reply(incoming, classified, reasoning)

    async def _llm_reply(self, incoming, classified, reasoning) -> tuple[str, str]:
        """Generate reply via local Ollama (Qwen3) or OpenAI-compat endpoint."""
        issues = "\n".join(
            f"- [{i.severity.upper()}] {i.title}: {i.explanation}"
            for i in reasoning.insights
        ) or "No issues detected."

        prompt = f"""You are a professional email assistant. Write a concise, helpful reply.

Original email:
Subject: {incoming.subject}
From: {incoming.sender}
Body: {incoming.body[:500]}

Detected intent: {classified.intent}
Priority: {classified.priority}
Issues found:
{issues}

Write a professional reply that:
1. Acknowledges the email appropriately for the intent
2. Addresses any flagged issues diplomatically
3. States next steps clearly
4. Is 3-5 sentences max

Reply body only, no subject line:"""

        import httpx
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "http://localhost:11434/api/generate",
                json={"model": "qwen2.5:7b", "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            body = resp.json()["response"].strip()

        subject = f"Re: {incoming.subject}"
        return body, subject

    def _template_reply(self, incoming, classified, reasoning) -> tuple[str, str]:
        """Rule-based reply templates."""
        templates = {
            "invoice": (
                f"Hi,\n\nThank you for submitting invoice for {incoming.subject}. "
                "We have received it and it is currently under review. "
                "You will hear from us within 2 business days.\n\nBest regards"
            ),
            "meeting_request": (
                f"Hi,\n\nThank you for reaching out. I'd be happy to connect regarding "
                f"'{incoming.subject}'. "
                + (f"I note your deadline of {classified.entities.deadline}. " if classified.entities.deadline else "")
                + "I'll send a calendar invite shortly.\n\nBest regards"
            ),
            "approval": (
                f"Hi,\n\nThank you for your approval request for '{incoming.subject}'. "
                "It has been forwarded to the appropriate team for review. "
                "You will receive a decision within 1 business day.\n\nBest regards"
            ),
        }
        body = templates.get(
            classified.intent,
            f"Hi,\n\nThank you for your email regarding '{incoming.subject}'. "
            "We have received it and will follow up shortly.\n\nBest regards"
        )
        return body, f"Re: {incoming.subject}"

    # ── Summary builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_summary(
        classified: ClassifiedEmail,
        doc: Optional[ExtractedDocument],
        reasoning: ReasoningResult,
        response: AgentResponse,
    ) -> str:
        parts = [
            f"Intent: {classified.intent} | Priority: {classified.priority}",
        ]
        if doc:
            parts.append(
                f"Document: {doc.doc_type}"
                + (f" | Amount: {doc.currency} {doc.total_amount:,.2f}" if doc.total_amount else "")
                + (f" | Vendor: {doc.vendor}" if doc.vendor else "")
            )
        if reasoning.insights:
            parts.append(
                f"Insights: {reasoning.critical_count} critical, "
                f"{reasoning.warning_count} warnings"
            )
        parts.append(
            f"Actions: {', '.join(a.action_type for a in response.actions) or 'none'}"
        )
        return " | ".join(parts)

    # ── LLM initialization ────────────────────────────────────────────────────

    @staticmethod
    def _init_llm():
        """Try to connect to local Ollama. Returns None if unavailable."""
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            if r.status_code == 200:
                logger.info("Qwen3 via Ollama — available")
                return True  # sentinel; actual calls made in _llm_reply
        except Exception:
            pass
        logger.info("Ollama unavailable — using template replies")
        return None
