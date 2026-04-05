"""
app/reasoning/cross_modal_reasoning.py

Cross-Modal Reasoning Engine — the project's core differentiator.

Reconciles EMAIL signals vs DOCUMENT signals across 8 dimensions:
  1. Deadline conflict          — email deadline ≠ document due date
  2. Amount mismatch            — stated amount ≠ document total (with tolerance)
  3. Missing document           — invoice-intent email with no attachment
  4. Vendor inconsistency       — sender domain ≠ vendor name
  5. Currency mismatch          — email currency ≠ document currency
  6. Duplicate detection        — same invoice number seen before
  7. Approval bottleneck        — approval email but no approver identified
  8. Urgency escalation         — sentiment frustrated + deadline imminent

Each insight carries:
  - severity:     critical | warning | info
  - confidence:   0.0–1.0
  - explanation:  human-readable explanation
  - action_hint:  recommended action for the agent
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from loguru import logger

from app.multimodal.layoutlm_model import ExtractedDocument
from app.nlp.email_classifier import ClassifiedEmail


# ─── Data contracts ───────────────────────────────────────────────────────────

@dataclass
class Insight:
    key: str                        # e.g. "deadline_conflict"
    severity: str                   # critical | warning | info
    confidence: float               # 0.0–1.0
    title: str                      # short human label
    explanation: str                # full reasoning
    action_hint: str                # what the agent should do
    evidence: dict = field(default_factory=dict)  # raw values that triggered it


@dataclass
class ReasoningResult:
    insights: list[Insight] = field(default_factory=list)
    risk_score: float = 0.0         # 0–1 composite risk
    recommended_actions: list[str] = field(default_factory=list)
    auto_processable: bool = True   # False if human review required
    reasoning_trace: list[str] = field(default_factory=list)

    def add(self, insight: Insight):
        self.insights.append(insight)

    @property
    def critical_count(self) -> int:
        return sum(1 for i in self.insights if i.severity == "critical")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.insights if i.severity == "warning")


# ─── Engine ───────────────────────────────────────────────────────────────────

class CrossModalReasoningEngine:
    """
    Reconciles signals from the email classifier and document processor.
    Returns a ReasoningResult with ranked insights and action hints.
    """

    # Tolerance for amount comparison (default: 1%)
    AMOUNT_TOLERANCE_PCT = 0.01
    # Max days for "imminent" deadline
    IMMINENT_DAYS = 3
    # Invoice number memory (replaced by VectorDB in production)
    _seen_invoice_numbers: set[str] = set()

    def reason(
        self,
        email: ClassifiedEmail,
        document: Optional[ExtractedDocument] = None,
    ) -> ReasoningResult:
        result = ReasoningResult()
        trace = result.reasoning_trace

        trace.append(f"Email intent: {email.intent} | priority: {email.priority}")
        trace.append(f"Document present: {document is not None}")

        # Run all reasoning checks
        self._check_missing_document(email, document, result)
        self._check_deadline_conflict(email, document, result)
        self._check_amount_mismatch(email, document, result)
        self._check_vendor_inconsistency(email, document, result)
        self._check_currency_mismatch(email, document, result)
        self._check_duplicate_invoice(email, document, result)
        self._check_approval_bottleneck(email, document, result)
        self._check_urgency_escalation(email, document, result)
        self._check_ocr_quality(email, document, result)

        # Compute composite risk score
        result.risk_score = self._compute_risk_score(result)

        # Determine if human review is needed
        result.auto_processable = (
            result.critical_count == 0 and result.risk_score < 0.6
        )

        # Build recommended actions
        result.recommended_actions = self._recommend_actions(email, document, result)

        trace.append(
            f"Risk score: {result.risk_score:.2f} | "
            f"Auto-processable: {result.auto_processable}"
        )
        logger.info(
            f"Reasoning complete — {len(result.insights)} insights, "
            f"risk={result.risk_score:.2f}"
        )
        return result

    # ── Individual reasoning checks ────────────────────────────────────────────

    def _check_missing_document(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """An invoice/approval email arrived with no parseable attachment."""
        if email.intent in ("invoice", "approval") and doc is None:
            result.add(Insight(
                key="missing_document",
                severity="warning",
                confidence=0.90,
                title="No attachment found",
                explanation=(
                    f"The email signals '{email.intent}' intent but no "
                    "parseable document was attached. This may be an incomplete "
                    "submission or the attachment failed to upload."
                ),
                action_hint="Reply requesting the missing attachment; defer action.",
                evidence={"intent": email.intent},
            ))

    def _check_deadline_conflict(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Email-stated deadline ≠ document due date."""
        email_deadline = email.entities.deadline
        doc_due = doc.due_date if doc else None

        if not (email_deadline and doc_due):
            return

        # Attempt date normalization
        ed = self._parse_date(email_deadline)
        dd = self._parse_date(doc_due)

        if ed and dd and abs((ed - dd).days) > 1:
            gap = abs((ed - dd).days)
            severity = "critical" if gap > 7 else "warning"
            result.add(Insight(
                key="deadline_conflict",
                severity=severity,
                confidence=0.85,
                title="Deadline conflict detected",
                explanation=(
                    f"The email states a deadline of '{email_deadline}' but "
                    f"the attached document shows '{doc_due}' — a discrepancy "
                    f"of {gap} days. This requires manual verification before action."
                ),
                action_hint="Flag for human review; do not auto-schedule until resolved.",
                evidence={
                    "email_deadline": email_deadline,
                    "doc_due_date": doc_due,
                    "gap_days": gap,
                },
            ))

    def _check_amount_mismatch(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Email-stated amount differs from document total beyond tolerance."""
        email_amount = email.entities.amount
        doc_amount = doc.total_amount if doc else None

        if not (email_amount and doc_amount):
            return

        diff = abs(email_amount - doc_amount)
        pct_diff = diff / max(email_amount, doc_amount)

        if pct_diff > self.AMOUNT_TOLERANCE_PCT:
            severity = "critical" if pct_diff > 0.05 else "warning"
            result.add(Insight(
                key="amount_mismatch",
                severity=severity,
                confidence=min(0.95, 0.7 + pct_diff * 2),
                title=f"Amount mismatch ({pct_diff*100:.1f}%)",
                explanation=(
                    f"Email references {email.entities.currency} {email_amount:,.2f} "
                    f"but the document total is {doc.currency} {doc_amount:,.2f} "
                    f"(difference: {diff:,.2f}, {pct_diff*100:.1f}%). "
                    "This may indicate a revised invoice or data entry error."
                ),
                action_hint="Hold payment; request clarification from vendor.",
                evidence={
                    "email_amount": email_amount,
                    "doc_amount": doc_amount,
                    "diff": diff,
                    "pct_diff": round(pct_diff, 4),
                },
            ))

    def _check_vendor_inconsistency(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Sender email domain doesn't match document vendor name."""
        if not doc or not doc.vendor:
            return

        sender = email.sender.lower()
        vendor = doc.vendor.lower()

        # Extract domain from sender
        domain_match = re.search(r"@([\w.-]+)", sender)
        if not domain_match:
            return
        domain = domain_match.group(1)
        domain_root = domain.split(".")[0]  # acme.com → acme

        # Check if vendor name tokens appear in domain
        vendor_tokens = re.findall(r"\w+", vendor)
        match_found = any(tok in domain_root or domain_root in tok for tok in vendor_tokens)

        if not match_found and len(vendor_tokens) > 0:
            result.add(Insight(
                key="vendor_inconsistency",
                severity="warning",
                confidence=0.70,
                title="Sender domain doesn't match vendor",
                explanation=(
                    f"The document names vendor '{doc.vendor}' but the email "
                    f"was sent from '{email.sender}'. This could indicate a "
                    "spoofed invoice or a billing agent acting on behalf of the vendor."
                ),
                action_hint="Verify sender identity before approving payment.",
                evidence={"sender": email.sender, "doc_vendor": doc.vendor},
            ))

    def _check_currency_mismatch(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Email currency ≠ document currency."""
        if not doc:
            return
        email_curr = email.entities.currency
        doc_curr = doc.currency
        if email_curr != doc_curr and email_curr != "USD":  # USD is default when absent
            result.add(Insight(
                key="currency_mismatch",
                severity="warning",
                confidence=0.80,
                title="Currency mismatch",
                explanation=(
                    f"Email references {email_curr} but the document specifies "
                    f"{doc_curr}. Exchange rate risk or billing error possible."
                ),
                action_hint="Confirm correct currency with vendor before processing.",
                evidence={"email_currency": email_curr, "doc_currency": doc_curr},
            ))

    def _check_duplicate_invoice(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Same invoice number submitted more than once."""
        if not doc or not doc.invoice_number:
            return

        inv_num = doc.invoice_number.strip().upper()
        if inv_num in self._seen_invoice_numbers:
            result.add(Insight(
                key="duplicate_invoice",
                severity="critical",
                confidence=0.95,
                title="Duplicate invoice detected",
                explanation=(
                    f"Invoice number '{inv_num}' has been seen before in this session. "
                    "Processing this would result in a duplicate payment."
                ),
                action_hint="Block payment; mark as duplicate; notify sender.",
                evidence={"invoice_number": inv_num},
            ))
        else:
            self._seen_invoice_numbers.add(inv_num)

    def _check_approval_bottleneck(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Approval request with no identifiable approver."""
        if email.intent != "approval":
            return

        if not email.entities.mentioned_people:
            result.add(Insight(
                key="approval_bottleneck",
                severity="warning",
                confidence=0.72,
                title="No approver identified",
                explanation=(
                    "This appears to be an approval request but no specific "
                    "approver or decision-maker was identified in the email. "
                    "Auto-routing is not possible."
                ),
                action_hint="Route to default approver queue; request explicit approver.",
                evidence={"intent": email.intent},
            ))

    def _check_urgency_escalation(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Frustrated tone + imminent deadline = escalation needed."""
        if email.sentiment != "frustrated":
            return

        deadline = email.entities.deadline
        is_imminent = False

        if deadline:
            parsed = self._parse_date(deadline)
            if parsed:
                days_left = (parsed - datetime.now()).days
                is_imminent = days_left <= self.IMMINENT_DAYS

        if email.priority == "urgent" or is_imminent:
            result.add(Insight(
                key="urgency_escalation",
                severity="critical",
                confidence=0.85,
                title="Urgent escalation required",
                explanation=(
                    f"Sender appears frustrated (sentiment: {email.sentiment}) "
                    f"with priority '{email.priority}'"
                    + (f" and deadline in ≤{self.IMMINENT_DAYS} days" if is_imminent else "")
                    + ". Immediate human attention recommended."
                ),
                action_hint="Escalate to human agent; send acknowledgment reply immediately.",
                evidence={
                    "sentiment": email.sentiment,
                    "priority": email.priority,
                    "deadline": deadline,
                },
            ))

    def _check_ocr_quality(
        self, email: ClassifiedEmail, doc: Optional[ExtractedDocument], result: ReasoningResult
    ):
        """Document OCR quality is too low to trust extracted fields."""
        if not doc or doc.ocr_quality >= 0.4:
            return

        result.add(Insight(
            key="poor_ocr_quality",
            severity="warning",
            confidence=0.78,
            title="Low OCR quality on attachment",
            explanation=(
                f"The document OCR quality score is {doc.ocr_quality:.0%}. "
                "Extracted fields (amount, dates, vendor) may be unreliable. "
                "A human should verify the document contents."
            ),
            action_hint="Request a clearer scan or digital PDF from sender.",
            evidence={"ocr_quality": doc.ocr_quality},
        ))

    # ── Scoring & recommendation ───────────────────────────────────────────────

    def _compute_risk_score(self, result: ReasoningResult) -> float:
        """Weighted risk score 0–1."""
        severity_weights = {"critical": 0.4, "warning": 0.15, "info": 0.05}
        score = sum(
            severity_weights.get(i.severity, 0) * i.confidence
            for i in result.insights
        )
        return min(1.0, score)

    def _recommend_actions(
        self,
        email: ClassifiedEmail,
        doc: Optional[ExtractedDocument],
        result: ReasoningResult,
    ) -> list[str]:
        actions: list[str] = []
        keys = {i.key for i in result.insights}

        if "duplicate_invoice" in keys:
            actions.append("BLOCK_PAYMENT")
        if "urgency_escalation" in keys:
            actions.append("ESCALATE")
            actions.append("SEND_ACKNOWLEDGMENT")
        if "missing_document" in keys:
            actions.append("REQUEST_ATTACHMENT")
        if "amount_mismatch" in keys or "deadline_conflict" in keys:
            actions.append("FLAG_FOR_REVIEW")
        if "vendor_inconsistency" in keys or "currency_mismatch" in keys:
            actions.append("VERIFY_SENDER")

        # Positive path actions (no blockers)
        if not actions and email.intent == "invoice" and doc:
            actions.append("PROCESS_PAYMENT")
        if email.intent == "meeting_request":
            actions.append("CREATE_CALENDAR_EVENT")
        if email.actionability == "actionable" and "CREATE_CALENDAR_EVENT" not in actions:
            actions.append("CREATE_TASK")
        if email.priority in ("urgent", "high"):
            actions.append("GENERATE_REPLY")

        return list(dict.fromkeys(actions))  # deduplicate while preserving order

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_date(raw: str) -> Optional[datetime]:
        formats = [
            "%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d",
            "%d-%m-%Y", "%B %d, %Y", "%b %d, %Y",
            "%d %B %Y", "%d %b %Y",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(raw.strip(), fmt)
            except ValueError:
                continue
        # Try relative
        raw_lower = raw.lower()
        now = datetime.now()
        if "eod" in raw_lower or "today" in raw_lower:
            return now.replace(hour=17, minute=0)
        if "tomorrow" in raw_lower:
            return now + timedelta(days=1)
        if "eow" in raw_lower or "end of week" in raw_lower:
            days_to_friday = (4 - now.weekday()) % 7
            return now + timedelta(days=days_to_friday)
        return None
