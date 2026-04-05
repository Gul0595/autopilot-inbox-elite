"""
app/training/dataset_builder.py

Synthetic dataset generator for:
  1. Email classification dataset (500 labeled samples)
  2. Document extraction dataset (annotated invoices/receipts)
  3. Combined email+document pairs (the rare differentiating dataset)

Run: python -m app.training.dataset_builder
"""

from __future__ import annotations

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from faker import Faker
from loguru import logger

fake = Faker()
random.seed(42)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── Email templates ──────────────────────────────────────────────────────────

INTENT_TEMPLATES = {
    "invoice": [
        "Please find attached invoice #{inv_num} for {amount} due by {date}. {extra}",
        "Invoice #{inv_num} — {amount} payable to {vendor} by {date}. {extra}",
        "Billing reminder: Invoice {inv_num} for {amount} is now {days} days overdue.",
        "As per our agreement, please process payment of {amount} by {date}.",
        "Hi, I'm following up on invoice {inv_num} sent on {past_date}. {extra}",
    ],
    "meeting_request": [
        "Would you be available for a {duration} call on {date} to discuss {topic}?",
        "Let's schedule a meeting regarding {topic}. Are you free on {date}?",
        "Can we sync up this {weekday} at {time} to go over {topic}?",
        "I'd like to set up a {duration} discussion. {date} works for me — how about you?",
        "Quick sync needed on {topic}. Could we meet {date} or {date2}?",
    ],
    "approval": [
        "Requesting approval for {topic} — total cost {amount}. Needs sign-off by {date}.",
        "Please approve the attached {doc_type} for {vendor}. Amount: {amount}.",
        "Seeking authorization to proceed with {topic}. Budget: {amount}.",
        "Can you approve this {doc_type}? Required by {date} to avoid delays.",
        "Approval needed ASAP: {topic} — {amount} expenditure requires your sign-off.",
    ],
    "follow_up": [
        "Just following up on my previous email regarding {topic}.",
        "Checking in — did you get a chance to review {topic}?",
        "Hi, wanted to circle back on {topic} from last {weekday}.",
        "Gentle reminder: {topic} is still pending your response.",
        "This is my {nth} follow-up regarding {topic}. Please advise.",
    ],
    "info": [
        "FYI — {topic} update for your awareness.",
        "Sharing the latest on {topic}. No action required.",
        "Here is the summary of {topic} for Q{quarter}.",
        "Please see the attached report on {topic}.",
        "Monthly update: {topic} — numbers attached.",
    ],
    "spam": [
        "Congratulations! You've been selected for {prize}.",
        "Limited time offer: {amount} off our premium service!",
        "Your account has been suspended — click here to verify.",
        "Make {amount} from home! Click here to learn more.",
        "You have {amount} waiting in your unclaimed account.",
    ],
}

PRIORITY_SIGNALS = {
    "urgent": ["URGENT:", "ASAP:", "Critical:", "Action Required:", "IMMEDIATE ATTENTION:"],
    "high":   ["Important:", "Priority:", "Time-sensitive:", "Please action:"],
    "medium": ["Request:", "Hi,", "Hello,", "Good morning,"],
    "low":    ["FYI:", "When you get a chance,", "No rush,", "Gentle reminder:"],
}

SENTIMENT_BOOSTERS = {
    "frustrated": [
        "This is unacceptable.",
        "I've reached out multiple times with no response.",
        "I'm extremely disappointed with the delay.",
        "This needs to be escalated immediately.",
    ],
    "positive": [
        "Thank you so much for your help!",
        "Really appreciate your quick response.",
        "Great work on this!",
    ],
    "negative": [
        "There seems to be an issue with this.",
        "I noticed several problems.",
        "This does not match what was agreed.",
    ],
    "neutral": [""],
}


def _fill_template(template: str) -> str:
    vendor = fake.company()
    inv_num = f"INV-{random.randint(1000, 9999)}"
    amount_val = round(random.uniform(500, 50000), 2)
    amount = f"${amount_val:,.2f}"
    date = (datetime.now() + timedelta(days=random.randint(3, 30))).strftime("%B %d, %Y")
    date2 = (datetime.now() + timedelta(days=random.randint(31, 45))).strftime("%B %d, %Y")
    past_date = (datetime.now() - timedelta(days=random.randint(7, 30))).strftime("%B %d, %Y")
    days = random.randint(1, 30)
    topic = random.choice([
        "Q4 budget proposal", "vendor contract renewal", "product launch plan",
        "security audit findings", "team restructuring", "new feature requirements",
        "compliance review", "annual performance review",
    ])
    doc_type = random.choice(["invoice", "contract", "purchase order", "expense report"])
    duration = random.choice(["15-minute", "30-minute", "1-hour"])
    weekday = random.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    time_str = f"{random.randint(9,16)}:{'00' if random.random() > 0.5 else '30'} {random.choice(['AM', 'PM'])}"
    nth = random.choice(["second", "third", "fourth"])
    quarter = random.choice(["1", "2", "3", "4"])
    prize = f"${random.randint(1000, 100000):,} gift card"
    extra = random.choice([
        "Please confirm receipt.",
        "Let me know if you need any clarification.",
        "Attached is the detailed breakdown.",
        "",
    ])

    return template.format(
        inv_num=inv_num, amount=amount, date=date, date2=date2, past_date=past_date,
        days=days, topic=topic, doc_type=doc_type, vendor=vendor, duration=duration,
        weekday=weekday, time=time_str, nth=nth, quarter=quarter, prize=prize, extra=extra,
    )


def build_email_dataset(n: int = 500) -> list[dict]:
    """Generate n labeled email samples."""
    samples = []
    intents = list(INTENT_TEMPLATES.keys())
    weights = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10]  # intent distribution

    for i in range(n):
        intent = random.choices(intents, weights=weights)[0]
        priority = random.choices(
            ["urgent", "high", "medium", "low"],
            weights=[0.10, 0.20, 0.50, 0.20]
        )[0]
        sentiment = random.choices(
            ["positive", "neutral", "negative", "frustrated"],
            weights=[0.15, 0.50, 0.25, 0.10]
        )[0]
        actionability = "actionable" if intent in ("invoice", "meeting_request", "approval", "follow_up") else "non-actionable"

        subject_prefix = random.choice(PRIORITY_SIGNALS[priority])
        template = random.choice(INTENT_TEMPLATES[intent])
        body = _fill_template(template)
        sentiment_extra = random.choice(SENTIMENT_BOOSTERS[sentiment])
        if sentiment_extra:
            body += f" {sentiment_extra}"

        subject = f"{subject_prefix} {fake.bs().title()}"

        samples.append({
            "id": str(uuid.uuid4()),
            "subject": subject,
            "body": body,
            "sender": fake.email(),
            "labels": {
                "intent": intent,
                "priority": priority,
                "sentiment": sentiment,
                "actionability": actionability,
            },
        })

    logger.info(f"Generated {len(samples)} email samples")
    return samples


def build_document_dataset(n: int = 200) -> list[dict]:
    """Generate n annotated document records (invoice/receipt fields)."""
    samples = []

    for i in range(n):
        vendor = fake.company()
        amount = round(random.uniform(100, 100000), 2)
        currency = random.choice(["USD", "EUR", "GBP", "INR"])
        date = (datetime.now() + timedelta(days=random.randint(-30, 60))).strftime("%B %d, %Y")
        inv_num = f"INV-{random.randint(1000, 9999)}" if random.random() > 0.3 else None
        doc_type = "invoice" if inv_num else "receipt"

        line_items = [
            {
                "description": fake.bs(),
                "quantity": random.randint(1, 10),
                "unit_price": round(random.uniform(10, 5000), 2),
            }
            for _ in range(random.randint(1, 5))
        ]

        samples.append({
            "id": str(uuid.uuid4()),
            "doc_type": doc_type,
            "annotations": {
                "vendor": vendor,
                "total_amount": amount,
                "currency": currency,
                "due_date": date,
                "invoice_number": inv_num,
            },
            "line_items": line_items,
            "ocr_quality": round(random.uniform(0.6, 1.0), 2),
        })

    logger.info(f"Generated {len(samples)} document samples")
    return samples


def build_paired_dataset(emails: list[dict], docs: list[dict]) -> list[dict]:
    """
    Create email+document pairs — the rare differentiating dataset.
    Introduces intentional mismatches for negative examples.
    """
    pairs = []
    invoice_emails = [e for e in emails if e["labels"]["intent"] == "invoice"]

    for email in invoice_emails[:len(docs)]:
        doc = random.choice(docs)
        # 30% chance of introducing a mismatch
        has_mismatch = random.random() < 0.30
        mismatch_type = None

        if has_mismatch:
            mismatch_type = random.choice(["amount", "deadline", "vendor"])
            if mismatch_type == "amount":
                # Document total is significantly different from email amount
                doc = dict(doc)
                doc["annotations"] = dict(doc["annotations"])
                doc["annotations"]["total_amount"] *= random.uniform(1.1, 2.0)

        pairs.append({
            "id": str(uuid.uuid4()),
            "email": email,
            "document": doc,
            "has_mismatch": has_mismatch,
            "mismatch_type": mismatch_type,
        })

    logger.info(f"Generated {len(pairs)} email+document pairs")
    return pairs


def save_datasets():
    """Build and save all datasets to data/processed/."""
    emails = build_email_dataset(500)
    docs = build_document_dataset(200)
    pairs = build_paired_dataset(emails, docs)

    (OUTPUT_DIR / "emails.jsonl").write_text(
        "\n".join(json.dumps(e) for e in emails)
    )
    (OUTPUT_DIR / "documents.jsonl").write_text(
        "\n".join(json.dumps(d) for d in docs)
    )
    (OUTPUT_DIR / "pairs.jsonl").write_text(
        "\n".join(json.dumps(p) for p in pairs)
    )

    logger.info(f"Datasets saved to {OUTPUT_DIR}/")
    logger.info(f"  emails.jsonl    : {len(emails)} samples")
    logger.info(f"  documents.jsonl : {len(docs)} samples")
    logger.info(f"  pairs.jsonl     : {len(pairs)} samples")

    # Stats
    intent_dist = {}
    for e in emails:
        intent = e["labels"]["intent"]
        intent_dist[intent] = intent_dist.get(intent, 0) + 1
    logger.info(f"Intent distribution: {intent_dist}")

    mismatch_count = sum(1 for p in pairs if p["has_mismatch"])
    logger.info(f"Pairs with mismatches: {mismatch_count}/{len(pairs)}")


if __name__ == "__main__":
    save_datasets()
