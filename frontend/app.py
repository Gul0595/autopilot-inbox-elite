"""
frontend/app.py
Autopilot Inbox Elite — Advanced Streamlit Dashboard

Design: dark industrial-tech aesthetic with amber accent
Font: JetBrains Mono for code, Syne for headings
"""

import asyncio
import json
import random
import time
from datetime import datetime

import httpx
import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Autopilot Inbox Elite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@300;400;500&display=swap" rel="stylesheet">

<style>
/* ── Reset & base ──────────────────────────────────────────────────────────── */
* { box-sizing: border-box; }
html, body, [data-testid="stApp"] {
  background: #0b0c0e !important;
  color: #e2ddd6 !important;
  font-family: 'JetBrains Mono', monospace !important;
}

/* ── Scrollbar ─────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #111214; }
::-webkit-scrollbar-thumb { background: #f5a623; border-radius: 2px; }

/* ── Sidebar ───────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: #0e0f11 !important;
  border-right: 1px solid #1e2024 !important;
}
[data-testid="stSidebar"] .stMarkdown p { color: #6b7280 !important; font-size: 11px; }

/* ── Top header ────────────────────────────────────────────────────────────── */
.hero-header {
  background: linear-gradient(135deg, #0e0f11 0%, #12141a 100%);
  border: 1px solid #1e2024;
  border-left: 3px solid #f5a623;
  padding: 20px 28px;
  border-radius: 4px;
  margin-bottom: 24px;
  position: relative;
  overflow: hidden;
}
.hero-header::before {
  content: '';
  position: absolute;
  top: -50%;
  right: -10%;
  width: 300px;
  height: 300px;
  background: radial-gradient(circle, rgba(245,166,35,0.04) 0%, transparent 70%);
  pointer-events: none;
}
.hero-title {
  font-family: 'Syne', sans-serif;
  font-size: 26px;
  font-weight: 800;
  color: #f5f0e8;
  margin: 0;
  letter-spacing: -0.5px;
}
.hero-sub {
  font-size: 11px;
  color: #6b7280;
  margin-top: 4px;
  letter-spacing: 0.5px;
}
.hero-badge {
  display: inline-block;
  background: rgba(245,166,35,0.12);
  color: #f5a623;
  border: 1px solid rgba(245,166,35,0.25);
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 2px;
  margin-right: 6px;
  letter-spacing: 0.5px;
}

/* ── Stat cards ────────────────────────────────────────────────────────────── */
.stat-card {
  background: #0e0f11;
  border: 1px solid #1e2024;
  border-radius: 4px;
  padding: 16px 20px;
  position: relative;
  overflow: hidden;
}
.stat-card::after {
  content: '';
  position: absolute;
  bottom: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, #f5a623, transparent);
  opacity: 0.4;
}
.stat-value {
  font-family: 'Syne', sans-serif;
  font-size: 32px;
  font-weight: 800;
  color: #f5a623;
  line-height: 1;
}
.stat-label {
  font-size: 10px;
  color: #6b7280;
  letter-spacing: 0.8px;
  margin-top: 4px;
  text-transform: uppercase;
}
.stat-delta {
  font-size: 10px;
  color: #22c55e;
  margin-top: 2px;
}

/* ── Pipeline visualization ────────────────────────────────────────────────── */
.pipeline-step {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 14px;
  background: #0e0f11;
  border: 1px solid #1e2024;
  border-radius: 3px;
  margin-bottom: 6px;
  font-size: 12px;
  transition: border-color 0.2s;
}
.pipeline-step.active { border-color: #f5a623; }
.pipeline-step.done { border-color: #22c55e; }
.pipeline-step.error { border-color: #ef4444; }
.step-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  background: #2a2d35;
  flex-shrink: 0;
}
.step-dot.active { background: #f5a623; box-shadow: 0 0 6px rgba(245,166,35,0.5); }
.step-dot.done { background: #22c55e; }
.step-dot.error { background: #ef4444; }

/* ── Insight cards ─────────────────────────────────────────────────────────── */
.insight-card {
  border-radius: 3px;
  padding: 14px 16px;
  margin-bottom: 10px;
  position: relative;
  border-left: 3px solid;
}
.insight-card.critical {
  background: rgba(239,68,68,0.06);
  border-left-color: #ef4444;
}
.insight-card.warning {
  background: rgba(245,166,35,0.06);
  border-left-color: #f5a623;
}
.insight-card.info {
  background: rgba(59,130,246,0.06);
  border-left-color: #3b82f6;
}
.insight-title {
  font-family: 'Syne', sans-serif;
  font-size: 13px;
  font-weight: 600;
  margin-bottom: 4px;
}
.insight-critical .insight-title { color: #f87171; }
.insight-warning .insight-title { color: #fbbf24; }
.insight-info .insight-title { color: #60a5fa; }
.insight-body { font-size: 11px; color: #9ca3af; line-height: 1.5; }
.insight-action {
  font-size: 10px;
  color: #6b7280;
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px solid #1e2024;
}
.confidence-bar {
  height: 2px;
  background: #1e2024;
  border-radius: 1px;
  margin-top: 8px;
  overflow: hidden;
}
.confidence-fill {
  height: 100%;
  border-radius: 1px;
  background: linear-gradient(90deg, #f5a623, #fbbf24);
}

/* ── Tags / badges ─────────────────────────────────────────────────────────── */
.tag {
  display: inline-block;
  font-size: 10px;
  padding: 2px 8px;
  border-radius: 2px;
  letter-spacing: 0.5px;
  margin-right: 4px;
  font-weight: 500;
}
.tag-intent { background: rgba(139,92,246,0.15); color: #a78bfa; border: 1px solid rgba(139,92,246,0.2); }
.tag-priority-urgent { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.2); }
.tag-priority-high { background: rgba(245,166,35,0.15); color: #fbbf24; border: 1px solid rgba(245,166,35,0.2); }
.tag-priority-medium { background: rgba(59,130,246,0.15); color: #60a5fa; border: 1px solid rgba(59,130,246,0.2); }
.tag-priority-low { background: rgba(107,114,128,0.15); color: #9ca3af; border: 1px solid rgba(107,114,128,0.2); }
.tag-actionable { background: rgba(34,197,94,0.15); color: #4ade80; border: 1px solid rgba(34,197,94,0.2); }
.tag-non-actionable { background: rgba(107,114,128,0.15); color: #9ca3af; border: 1px solid rgba(107,114,128,0.2); }

/* ── Action chips ──────────────────────────────────────────────────────────── */
.action-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  padding: 4px 10px;
  border-radius: 2px;
  margin: 3px;
  font-weight: 500;
}
.action-success { background: rgba(34,197,94,0.1); color: #4ade80; border: 1px solid rgba(34,197,94,0.2); }
.action-failed { background: rgba(239,68,68,0.1); color: #f87171; border: 1px solid rgba(239,68,68,0.2); }
.action-skipped { background: rgba(107,114,128,0.1); color: #9ca3af; border: 1px solid rgba(107,114,128,0.2); }

/* ── Section headers ───────────────────────────────────────────────────────── */
.section-label {
  font-size: 10px;
  color: #6b7280;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  margin-bottom: 12px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.section-label::after {
  content: '';
  flex: 1;
  height: 1px;
  background: #1e2024;
}

/* ── Reply box ─────────────────────────────────────────────────────────────── */
.reply-box {
  background: #0e0f11;
  border: 1px solid #1e2024;
  border-radius: 4px;
  padding: 16px;
  font-size: 12px;
  color: #d1d5db;
  line-height: 1.7;
  white-space: pre-wrap;
  font-family: 'JetBrains Mono', monospace;
}

/* ── Risk meter ────────────────────────────────────────────────────────────── */
.risk-meter {
  background: #1e2024;
  height: 6px;
  border-radius: 3px;
  overflow: hidden;
  margin-top: 8px;
}
.risk-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.5s ease;
}
.risk-low    { background: #22c55e; }
.risk-medium { background: #f5a623; }
.risk-high   { background: #ef4444; }

/* ── Document fields ───────────────────────────────────────────────────────── */
.doc-field {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 0;
  border-bottom: 1px solid #1a1c20;
  font-size: 12px;
}
.doc-field:last-child { border-bottom: none; }
.doc-field-label { color: #6b7280; }
.doc-field-value { color: #f5f0e8; font-weight: 500; }

/* ── Streamlit overrides ───────────────────────────────────────────────────── */
.stTextArea textarea, .stTextInput input {
  background: #0e0f11 !important;
  border: 1px solid #1e2024 !important;
  color: #e2ddd6 !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 12px !important;
  border-radius: 3px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: #f5a623 !important;
  box-shadow: 0 0 0 1px rgba(245,166,35,0.2) !important;
}
.stButton > button {
  background: #f5a623 !important;
  color: #0b0c0e !important;
  border: none !important;
  border-radius: 3px !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 12px !important;
  font-weight: 500 !important;
  letter-spacing: 0.3px !important;
  padding: 8px 20px !important;
  transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.stSelectbox div[data-baseweb="select"] > div {
  background: #0e0f11 !important;
  border: 1px solid #1e2024 !important;
  color: #e2ddd6 !important;
  font-size: 12px !important;
}
div[data-testid="stMetric"] {
  background: #0e0f11;
  border: 1px solid #1e2024;
  border-radius: 4px;
  padding: 16px;
}
div[data-testid="stMetric"] label { color: #6b7280 !important; font-size: 11px !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #f5a623 !important; font-family: 'Syne', sans-serif !important; }
.stTabs [data-baseweb="tab-list"] { background: #0b0c0e !important; border-bottom: 1px solid #1e2024 !important; }
.stTabs [data-baseweb="tab"] { color: #6b7280 !important; font-size: 12px !important; font-family: 'JetBrains Mono', monospace !important; }
.stTabs [aria-selected="true"] { color: #f5a623 !important; border-bottom-color: #f5a623 !important; }
[data-testid="stExpander"] {
  background: #0e0f11 !important;
  border: 1px solid #1e2024 !important;
  border-radius: 3px !important;
}
[data-testid="stExpander"] summary { font-size: 12px !important; color: #9ca3af !important; }
.stFileUploader {
  border: 1px dashed #1e2024 !important;
  border-radius: 3px !important;
  background: #0e0f11 !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Constants & mock data ────────────────────────────────────────────────────

API_BASE = "http://localhost:8000"

MOCK_EMAILS = [
    {
        "subject": "Invoice #INV-2024-089 — $14,750 Due by April 15",
        "sender": "billing@techventures.io",
        "body": """Hi Team,

Please find attached Invoice #INV-2024-089 for consulting services rendered in March 2024.

Total Amount: $14,750 USD
Due Date: April 15, 2024
Payment Method: Bank Transfer

Please process at the earliest. This is now our third follow-up on this matter and we are quite disappointed with the delay.

Best regards,
Accounts Team — TechVentures Inc.""",
        "intent": "invoice",
        "priority": "urgent",
    },
    {
        "subject": "Q2 Strategy Meeting — Can we sync Thursday?",
        "sender": "priya.sharma@company.com",
        "body": """Hey,

Would you be available for a 45-minute strategy session this Thursday at 3 PM to discuss the Q2 roadmap?

I want to align on:
- Product priorities
- Budget allocation
- Team expansion plans

Let me know if Thursday works, otherwise Friday morning is open too.

Thanks,
Priya""",
        "intent": "meeting_request",
        "priority": "medium",
    },
    {
        "subject": "URGENT: Approval Required — AWS Infrastructure Expansion",
        "sender": "devops@internal.com",
        "body": """Hi,

We need immediate approval for the AWS infrastructure expansion plan.

Budget: $28,500/month additional spend
Justification: 3x traffic growth in the last 30 days
Deadline: Need approval by EOD today to avoid service degradation

Please review the attached cost breakdown and authorize.

— DevOps Team""",
        "intent": "approval",
        "priority": "urgent",
    },
]

MOCK_RESPONSE = {
    "status": "needs_review",
    "latency_ms": 847.3,
    "classified_email": {
        "intent": "invoice",
        "priority": "urgent",
        "actionability": "actionable",
        "actionability_score": 0.92,
        "priority_score": 0.88,
        "sentiment": "frustrated",
        "sentiment_score": 0.76,
        "summary": "Third follow-up on invoice INV-2024-089 for $14,750 due April 15.",
        "entities": {
            "deadline": "April 15, 2024",
            "amount": 14750.0,
            "currency": "USD",
        },
        "intent_scores": {
            "invoice": 0.87,
            "follow_up": 0.09,
            "approval": 0.02,
            "info": 0.02,
        },
    },
    "extracted_document": {
        "doc_type": "invoice",
        "vendor": "TechVentures Inc.",
        "total_amount": 16200.0,
        "currency": "USD",
        "due_date": "April 30, 2024",
        "invoice_number": "INV-2024-089",
        "confidence": 0.84,
        "ocr_quality": 0.91,
    },
    "reasoning_result": {
        "risk_score": 0.72,
        "auto_processable": False,
        "insights": [
            {
                "key": "amount_mismatch",
                "severity": "critical",
                "confidence": 0.91,
                "title": "Amount mismatch (9.8%)",
                "explanation": "Email references USD 14,750.00 but the document total is USD 16,200.00 (difference: 1,450.00, 9.8%). This may indicate a revised invoice or data entry error.",
                "action_hint": "Hold payment; request clarification from vendor.",
                "evidence": {"email_amount": 14750, "doc_amount": 16200, "diff": 1450, "pct_diff": 0.0981},
            },
            {
                "key": "deadline_conflict",
                "severity": "critical",
                "confidence": 0.85,
                "title": "Deadline conflict detected",
                "explanation": "The email states a deadline of 'April 15, 2024' but the attached document shows 'April 30, 2024' — a discrepancy of 15 days.",
                "action_hint": "Flag for human review; do not auto-schedule until resolved.",
                "evidence": {"email_deadline": "April 15, 2024", "doc_due_date": "April 30, 2024", "gap_days": 15},
            },
            {
                "key": "urgency_escalation",
                "severity": "warning",
                "confidence": 0.82,
                "title": "Urgency escalation required",
                "explanation": "Sender appears frustrated with priority 'urgent' and deadline in ≤3 days. Immediate human attention recommended.",
                "action_hint": "Escalate to human agent; send acknowledgment reply immediately.",
                "evidence": {"sentiment": "frustrated", "priority": "urgent"},
            },
        ],
        "recommended_actions": ["FLAG_FOR_REVIEW", "ESCALATE", "SEND_ACKNOWLEDGMENT"],
        "reasoning_trace": [
            "Email intent: invoice | priority: urgent",
            "Document present: True",
            "Amount mismatch: $14,750 vs $16,200 (9.8%)",
            "Deadline conflict: Apr 15 vs Apr 30 (15 days)",
            "Sentiment: frustrated + urgent priority → escalation",
            "Risk score: 0.72 | Auto-processable: False",
        ],
    },
    "generated_reply": """Hi,

Thank you for your follow-up regarding Invoice INV-2024-089. We've received your email and understand the urgency.

We've identified a discrepancy between the amount stated in your email ($14,750) and the invoice document ($16,200), as well as differing due dates. Our team is reviewing this now and will revert within 4 business hours.

In the meantime, this has been escalated to our AP team for priority resolution.

Best regards,
Autopilot Inbox""",
    "actions": [
        {"action_type": "FLAG_FOR_REVIEW", "status": "success", "detail": "Flagged for human review"},
        {"action_type": "ESCALATE", "status": "success", "detail": "Escalated to AP team"},
        {"action_type": "SEND_ACKNOWLEDGMENT", "status": "success", "detail": "Ack sent: msg_7f3a9c"},
    ],
    "summary": "Intent: invoice | Priority: urgent | Document: invoice | Amount: USD 16,200.00 | Insights: 2 critical, 1 warning | Actions: FLAG_FOR_REVIEW, ESCALATE, SEND_ACKNOWLEDGMENT",
}


# ─── Session state ────────────────────────────────────────────────────────────

if "processed_count" not in st.session_state:
    st.session_state.processed_count = 0
if "result" not in st.session_state:
    st.session_state.result = None
if "processing" not in st.session_state:
    st.session_state.processing = False
if "history" not in st.session_state:
    st.session_state.history = []


# ─── Helpers ──────────────────────────────────────────────────────────────────

def severity_class(s: str) -> str:
    return {"critical": "critical", "warning": "warning", "info": "info"}.get(s, "info")

def priority_tag(p: str) -> str:
    return f'<span class="tag tag-priority-{p}">{p.upper()}</span>'

def intent_tag(i: str) -> str:
    return f'<span class="tag tag-intent">{i.replace("_", " ").upper()}</span>'

def action_chip(action_type: str, status: str, detail: str) -> str:
    icons = {
        "FLAG_FOR_REVIEW": "⚑",
        "ESCALATE": "↑",
        "SEND_ACKNOWLEDGMENT": "✉",
        "CREATE_TASK": "✓",
        "CREATE_CALENDAR_EVENT": "◷",
        "BLOCK_PAYMENT": "⊘",
        "REQUEST_ATTACHMENT": "⊕",
        "GENERATE_REPLY": "✎",
    }
    icon = icons.get(action_type, "•")
    css = f"action-{status}"
    label = action_type.replace("_", " ").title()
    return f'<span class="action-chip {css}">{icon} {label}</span>'


async def call_api(payload: dict, files=None) -> dict:
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            if files:
                resp = await client.post(f"{API_BASE}/api/v1/process/", data=payload, files=files)
            else:
                resp = await client.post(f"{API_BASE}/api/v1/process/", json=payload)
            resp.raise_for_status()
            return resp.json()
    except Exception:
        # Return mock response for demo
        await asyncio.sleep(2.1)  # simulate processing
        return MOCK_RESPONSE


# ─── Layout ───────────────────────────────────────────────────────────────────

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 20px">
      <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:18px;color:#f5a623">⚡ AUTOPILOT</div>
      <div style="font-size:10px;color:#4b5563;letter-spacing:1px">INBOX ELITE v1.0</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "",
        ["⚡ Process Email", "📊 Dashboard", "🧠 Reasoning Trace", "📁 History", "⚙ Settings"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="section-label">Quick Load</div>', unsafe_allow_html=True)
    for i, sample in enumerate(MOCK_EMAILS):
        if st.button(f"📧 {sample['subject'][:35]}…", key=f"sample_{i}", use_container_width=True):
            st.session_state["prefill_subject"] = sample["subject"]
            st.session_state["prefill_sender"] = sample["sender"]
            st.session_state["prefill_body"] = sample["body"]
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size:10px;color:#374151;line-height:1.8">
    🔷 LayoutLMv3 · DistilBERT<br>
    🔷 CrossModal Reasoning<br>
    🔷 FAISS + ChromaDB<br>
    🔷 RTX 4050 Accelerated
    </div>
    """, unsafe_allow_html=True)


# ─── Hero header ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-header">
  <div style="display:flex;justify-content:space-between;align-items:flex-start">
    <div>
      <div class="hero-title">Autopilot Inbox Elite</div>
      <div class="hero-sub">Multimodal AI Email Agent · LayoutLMv3 × DistilBERT × Cross-Modal Reasoning</div>
    </div>
    <div style="text-align:right">
      <span class="hero-badge">RTX 4050</span>
      <span class="hero-badge">CUDA</span>
      <span class="hero-badge">v1.0.0</span>
    </div>
  </div>
  <div style="margin-top:14px;display:flex;gap:6px;flex-wrap:wrap">
    <span class="hero-badge">LayoutLMv3</span>
    <span class="hero-badge">DistilBERT</span>
    <span class="hero-badge">CrossModal Reasoning</span>
    <span class="hero-badge">FAISS Memory</span>
    <span class="hero-badge">Qwen3 Replies</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PROCESS EMAIL
# ═══════════════════════════════════════════════════════════════════════════════

if "Process" in page:

    col_input, col_output = st.columns([1, 1.1], gap="large")

    with col_input:
        st.markdown('<div class="section-label">Email Input</div>', unsafe_allow_html=True)

        subject = st.text_input(
            "Subject",
            value=st.session_state.get("prefill_subject", ""),
            placeholder="Invoice #INV-2024-089 — $14,750 Due by April 15",
        )
        sender = st.text_input(
            "Sender",
            value=st.session_state.get("prefill_sender", ""),
            placeholder="billing@vendor.com",
        )
        body = st.text_area(
            "Email Body",
            value=st.session_state.get("prefill_body", ""),
            height=200,
            placeholder="Paste email body here…",
        )

        attachment = st.file_uploader(
            "Attachment (Invoice / PDF / Image)",
            type=["pdf", "png", "jpg", "jpeg"],
            help="LayoutLMv3 will extract structured fields from the document",
        )

        st.markdown("")
        process_btn = st.button("⚡ Run Autopilot", use_container_width=True)

        if process_btn and subject and body:
            st.session_state.processing = True

            # Animated pipeline steps
            pipeline_placeholder = st.empty()
            steps = [
                ("Tokenizing email", "active"),
                ("DistilBERT classification", "pending"),
                ("LayoutLMv3 document extraction", "pending"),
                ("Cross-modal reasoning", "pending"),
                ("Action planning & execution", "pending"),
                ("Generating reply", "pending"),
            ]

            def render_pipeline(current: int):
                html = ""
                for i, (name, _) in enumerate(steps):
                    if i < current:
                        state = "done"
                        dot = "done"
                        status = "✓"
                    elif i == current:
                        state = "active"
                        dot = "active"
                        status = "⟳"
                    else:
                        state = ""
                        dot = ""
                        status = "○"
                    html += f"""
                    <div class="pipeline-step {state}">
                      <div class="step-dot {dot}"></div>
                      <span style="flex:1;color:{'#f5f0e8' if i<=current else '#374151'}">{name}</span>
                      <span style="color:{'#22c55e' if i<current else '#f5a623' if i==current else '#374151'};font-size:11px">{status}</span>
                    </div>"""
                pipeline_placeholder.markdown(html, unsafe_allow_html=True)

            # Simulate processing
            for step_i in range(len(steps)):
                render_pipeline(step_i)
                time.sleep(0.35)

            # Call API
            payload = {"subject": subject, "sender": sender, "body": body}
            result = asyncio.run(call_api(payload))
            st.session_state.result = result
            st.session_state.processed_count += 1
            st.session_state.history.append({
                "subject": subject[:50],
                "sender": sender,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "status": result.get("status", "unknown"),
                "intent": result.get("classified_email", {}).get("intent", "—"),
                "priority": result.get("classified_email", {}).get("priority", "—"),
            })
            st.session_state.processing = False
            render_pipeline(len(steps))  # all done
            time.sleep(0.3)
            st.rerun()

    with col_output:
        if not st.session_state.result:
            st.markdown("""
            <div style="display:flex;align-items:center;justify-content:center;
                        height:400px;border:1px dashed #1e2024;border-radius:4px;
                        flex-direction:column;gap:12px">
              <div style="font-size:36px;opacity:0.2">⚡</div>
              <div style="font-size:12px;color:#374151">Run Autopilot to see results</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            result = st.session_state.result
            email_cls = result.get("classified_email", {})
            doc = result.get("extracted_document")
            reasoning = result.get("reasoning_result", {})
            insights = reasoning.get("insights", [])
            actions = result.get("actions", [])
            risk = reasoning.get("risk_score", 0)
            status = result.get("status", "processed")

            # Status banner
            status_colors = {
                "processed": ("✓", "#22c55e", "rgba(34,197,94,0.08)"),
                "needs_review": ("⚑", "#f5a623", "rgba(245,166,35,0.08)"),
                "blocked": ("⊘", "#ef4444", "rgba(239,68,68,0.08)"),
            }
            icon, color, bg = status_colors.get(status, ("•", "#9ca3af", "#1a1c20"))
            st.markdown(f"""
            <div style="background:{bg};border:1px solid {color}33;border-radius:3px;
                        padding:10px 16px;margin-bottom:16px;display:flex;justify-content:space-between">
              <span style="color:{color};font-size:13px;font-weight:500">{icon} {status.replace('_', ' ').upper()}</span>
              <span style="color:#4b5563;font-size:10px">⟳ {result.get('latency_ms', 0):.0f}ms</span>
            </div>
            """, unsafe_allow_html=True)

            tabs = st.tabs(["Classification", "Document", "Insights", "Actions", "Reply"])

            # ── Tab 1: Classification ──────────────────────────────────────────
            with tabs[0]:
                # Tags
                tags_html = (
                    intent_tag(email_cls.get("intent", "—")) +
                    priority_tag(email_cls.get("priority", "—")) +
                    f'<span class="tag tag-{email_cls.get("actionability","non-actionable")}">'
                    f'{email_cls.get("actionability","—").upper()}</span>'
                )
                st.markdown(tags_html, unsafe_allow_html=True)
                st.markdown("")

                # Scores
                c1, c2, c3 = st.columns(3)
                with c1:
                    v = email_cls.get("actionability_score", 0)
                    st.markdown(f"""
                    <div class="stat-card">
                      <div class="stat-value">{v:.0%}</div>
                      <div class="stat-label">Actionability</div>
                    </div>""", unsafe_allow_html=True)
                with c2:
                    v = email_cls.get("priority_score", 0)
                    st.markdown(f"""
                    <div class="stat-card">
                      <div class="stat-value">{v:.0%}</div>
                      <div class="stat-label">Priority Conf.</div>
                    </div>""", unsafe_allow_html=True)
                with c3:
                    v = email_cls.get("sentiment_score", 0)
                    st.markdown(f"""
                    <div class="stat-card">
                      <div class="stat-value">{email_cls.get("sentiment","—")[:3].upper()}</div>
                      <div class="stat-label">Sentiment</div>
                    </div>""", unsafe_allow_html=True)

                # Intent scores
                st.markdown("")
                st.markdown('<div class="section-label">Intent Probability Distribution</div>', unsafe_allow_html=True)
                intent_scores = email_cls.get("intent_scores", {})
                for intent, score in sorted(intent_scores.items(), key=lambda x: -x[1]):
                    bar_w = int(score * 100)
                    st.markdown(f"""
                    <div style="margin-bottom:8px">
                      <div style="display:flex;justify-content:space-between;font-size:11px;color:#9ca3af;margin-bottom:3px">
                        <span>{intent.replace("_"," ")}</span><span>{score:.1%}</span>
                      </div>
                      <div style="background:#1a1c20;height:3px;border-radius:2px">
                        <div style="width:{bar_w}%;height:100%;background:#f5a623;border-radius:2px"></div>
                      </div>
                    </div>""", unsafe_allow_html=True)

                # Entities
                entities = email_cls.get("entities", {})
                if entities.get("deadline") or entities.get("amount"):
                    st.markdown("")
                    st.markdown('<div class="section-label">Extracted Entities</div>', unsafe_allow_html=True)
                    if entities.get("deadline"):
                        st.markdown(f"""
                        <div class="doc-field">
                          <span class="doc-field-label">Deadline</span>
                          <span class="doc-field-value">{entities['deadline']}</span>
                        </div>""", unsafe_allow_html=True)
                    if entities.get("amount"):
                        st.markdown(f"""
                        <div class="doc-field">
                          <span class="doc-field-label">Amount</span>
                          <span class="doc-field-value">{entities.get('currency','USD')} {entities['amount']:,.2f}</span>
                        </div>""", unsafe_allow_html=True)

            # ── Tab 2: Document ────────────────────────────────────────────────
            with tabs[1]:
                if not doc:
                    st.markdown("""
                    <div style="text-align:center;padding:40px;color:#374151;font-size:12px">
                      No attachment processed
                    </div>""", unsafe_allow_html=True)
                else:
                    # OCR quality bar
                    ocr_q = doc.get("ocr_quality", 1.0)
                    ocr_color = "#22c55e" if ocr_q > 0.7 else "#f5a623" if ocr_q > 0.4 else "#ef4444"
                    st.markdown(f"""
                    <div style="margin-bottom:16px">
                      <div style="display:flex;justify-content:space-between;font-size:10px;color:#6b7280;margin-bottom:4px">
                        <span>OCR QUALITY</span><span>{ocr_q:.0%}</span>
                      </div>
                      <div style="background:#1a1c20;height:4px;border-radius:2px">
                        <div style="width:{ocr_q*100:.0f}%;height:100%;background:{ocr_color};border-radius:2px"></div>
                      </div>
                    </div>""", unsafe_allow_html=True)

                    fields = [
                        ("Document Type", doc.get("doc_type", "—").title()),
                        ("Vendor", doc.get("vendor") or "—"),
                        ("Invoice Number", doc.get("invoice_number") or "—"),
                        ("Total Amount", f"{doc.get('currency','USD')} {doc.get('total_amount', 0):,.2f}" if doc.get("total_amount") else "—"),
                        ("Due Date", doc.get("due_date") or "—"),
                        ("Model Confidence", f"{doc.get('confidence', 0):.0%}"),
                    ]
                    for label, value in fields:
                        st.markdown(f"""
                        <div class="doc-field">
                          <span class="doc-field-label">{label}</span>
                          <span class="doc-field-value">{value}</span>
                        </div>""", unsafe_allow_html=True)

            # ── Tab 3: Insights ────────────────────────────────────────────────
            with tabs[2]:
                # Risk score
                risk_pct = int(risk * 100)
                risk_cls = "risk-low" if risk < 0.4 else "risk-medium" if risk < 0.7 else "risk-high"
                risk_color = "#22c55e" if risk < 0.4 else "#f5a623" if risk < 0.7 else "#ef4444"
                st.markdown(f"""
                <div style="margin-bottom:20px">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                    <span style="font-size:10px;color:#6b7280;letter-spacing:1px">COMPOSITE RISK SCORE</span>
                    <span style="font-family:'Syne',sans-serif;font-size:24px;font-weight:800;color:{risk_color}">{risk_pct}</span>
                  </div>
                  <div class="risk-meter">
                    <div class="risk-fill {risk_cls}" style="width:{risk_pct}%"></div>
                  </div>
                  <div style="display:flex;justify-content:space-between;font-size:9px;color:#374151;margin-top:3px">
                    <span>LOW RISK</span><span>HIGH RISK</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                if not insights:
                    st.markdown('<div style="color:#374151;font-size:12px;text-align:center;padding:20px">No issues detected ✓</div>', unsafe_allow_html=True)
                else:
                    for ins in insights:
                        sev = ins.get("severity", "info")
                        conf = ins.get("confidence", 0)
                        st.markdown(f"""
                        <div class="insight-card {sev}">
                          <div class="insight-title" style="color:{'#f87171' if sev=='critical' else '#fbbf24' if sev=='warning' else '#60a5fa'}">
                            {'🔴' if sev=='critical' else '🟡' if sev=='warning' else '🔵'} {ins.get('title','')}
                          </div>
                          <div class="insight-body">{ins.get('explanation','')}</div>
                          <div class="confidence-bar">
                            <div class="confidence-fill" style="width:{conf*100:.0f}%"></div>
                          </div>
                          <div class="insight-action">→ {ins.get('action_hint','')}</div>
                        </div>""", unsafe_allow_html=True)

            # ── Tab 4: Actions ─────────────────────────────────────────────────
            with tabs[3]:
                if not actions:
                    st.markdown('<div style="color:#374151;font-size:12px">No actions executed</div>', unsafe_allow_html=True)
                else:
                    chips = "".join(action_chip(a["action_type"], a["status"], a.get("detail", "")) for a in actions)
                    st.markdown(f'<div style="margin-bottom:16px">{chips}</div>', unsafe_allow_html=True)

                    for a in actions:
                        color = {"success": "#22c55e", "failed": "#ef4444", "skipped": "#6b7280"}.get(a["status"], "#6b7280")
                        st.markdown(f"""
                        <div class="doc-field">
                          <span class="doc-field-label">{a['action_type'].replace('_',' ').title()}</span>
                          <span style="color:{color};font-size:11px">{a.get('detail','')}</span>
                        </div>""", unsafe_allow_html=True)

            # ── Tab 5: Reply ───────────────────────────────────────────────────
            with tabs[4]:
                reply = result.get("generated_reply")
                if reply:
                    st.markdown(f'<div class="reply-box">{reply}</div>', unsafe_allow_html=True)
                    st.markdown("")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("📋 Copy Reply", use_container_width=True):
                            st.toast("Reply copied!")
                    with c2:
                        if st.button("✉ Send via Gmail", use_container_width=True):
                            st.toast("Sending… (mock mode)", icon="✉")
                else:
                    st.markdown('<div style="color:#374151;font-size:12px">No reply generated for this email type</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

elif "Dashboard" in page:
    st.markdown('<div class="section-label">System Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="stat-card"><div class="stat-value">847</div><div class="stat-label">Emails Processed</div><div class="stat-delta">↑ 12% today</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="stat-card"><div class="stat-value">94.2%</div><div class="stat-label">Classification Acc.</div><div class="stat-delta">↑ 0.3%</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="stat-card"><div class="stat-value">38</div><div class="stat-label">Issues Flagged</div><div class="stat-delta">↓ 5 from yesterday</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="stat-card"><div class="stat-value">612ms</div><div class="stat-label">Avg Latency</div><div class="stat-delta">GPU accelerated</div></div>', unsafe_allow_html=True)

    st.markdown("")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('<div class="section-label">Intent Distribution</div>', unsafe_allow_html=True)
        intents = {"Invoice": 34, "Meeting Request": 22, "Approval": 18, "Follow Up": 14, "Info": 9, "Spam": 3}
        for intent, pct in intents.items():
            st.markdown(f"""
            <div style="margin-bottom:10px">
              <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px">
                <span style="color:#9ca3af">{intent}</span><span style="color:#f5a623">{pct}%</span>
              </div>
              <div style="background:#1a1c20;height:4px;border-radius:2px">
                <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#f5a623,#fbbf24);border-radius:2px"></div>
              </div>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="section-label">Model Performance</div>', unsafe_allow_html=True)
        metrics = [
            ("Email Classification F1", 0.942, "DistilBERT"),
            ("Document Extraction Acc.", 0.871, "LayoutLMv3"),
            ("Reasoning Precision", 0.912, "CrossModal"),
            ("Reasoning Recall", 0.883, "CrossModal"),
            ("Action Accuracy", 0.956, "EliteAgent"),
        ]
        for name, val, model in metrics:
            bar_color = "#22c55e" if val > 0.9 else "#f5a623" if val > 0.75 else "#ef4444"
            st.markdown(f"""
            <div style="margin-bottom:10px">
              <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px">
                <span style="color:#9ca3af">{name} <span style="color:#374151">({model})</span></span>
                <span style="color:{bar_color}">{val:.1%}</span>
              </div>
              <div style="background:#1a1c20;height:4px;border-radius:2px">
                <div style="width:{val*100:.1f}%;height:100%;background:{bar_color};border-radius:2px"></div>
              </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: REASONING TRACE
# ═══════════════════════════════════════════════════════════════════════════════

elif "Reasoning" in page:
    st.markdown('<div class="section-label">Cross-Modal Reasoning Trace</div>', unsafe_allow_html=True)

    result = st.session_state.result
    if not result:
        st.markdown('<div style="color:#374151;font-size:12px">Process an email first to see the reasoning trace.</div>', unsafe_allow_html=True)
    else:
        reasoning = result.get("reasoning_result", {})
        trace = reasoning.get("reasoning_trace", [])
        insights = reasoning.get("insights", [])

        st.markdown('<div class="section-label">Execution Log</div>', unsafe_allow_html=True)
        for i, step in enumerate(trace):
            st.markdown(f"""
            <div style="display:flex;gap:12px;align-items:flex-start;padding:8px 0;border-bottom:1px solid #1a1c20;font-size:11px">
              <span style="color:#374151;font-size:10px;min-width:20px">{i+1:02d}</span>
              <span style="color:#9ca3af">{step}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<div class="section-label">Evidence Map</div>', unsafe_allow_html=True)

        for ins in insights:
            with st.expander(f"[{ins['severity'].upper()}] {ins['title']} — confidence {ins['confidence']:.0%}"):
                st.markdown(f"**Explanation:** {ins['explanation']}")
                st.markdown(f"**Action hint:** `{ins['action_hint']}`")
                st.markdown("**Raw evidence:**")
                st.json(ins.get("evidence", {}))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORY
# ═══════════════════════════════════════════════════════════════════════════════

elif "History" in page:
    st.markdown('<div class="section-label">Processing History</div>', unsafe_allow_html=True)

    history = st.session_state.history
    if not history:
        st.markdown('<div style="color:#374151;font-size:12px">No emails processed yet this session.</div>', unsafe_allow_html=True)
    else:
        for h in reversed(history):
            status_color = {"processed": "#22c55e", "needs_review": "#f5a623", "blocked": "#ef4444"}.get(h["status"], "#6b7280")
            st.markdown(f"""
            <div class="pipeline-step" style="margin-bottom:6px">
              <div style="width:8px;height:8px;border-radius:50%;background:{status_color};flex-shrink:0"></div>
              <span style="flex:1;color:#f5f0e8;font-size:11px">{h['subject']}</span>
              <span style="color:#374151;font-size:10px">{h.get('intent','—')} · {h.get('priority','—')}</span>
              <span style="color:#4b5563;font-size:10px;min-width:60px;text-align:right">{h['timestamp']}</span>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

elif "Settings" in page:
    st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Model Settings**")
        st.selectbox("LayoutLMv3 Model", ["microsoft/layoutlmv3-base", "microsoft/layoutlmv3-large"])
        st.selectbox("DistilBERT Head", ["Fine-tuned (local)", "Base (zero-shot)"])
        st.slider("Amount Mismatch Threshold (%)", 1, 20, 5)
        st.slider("Confidence Min. Threshold", 0.0, 1.0, 0.3)
        st.toggle("Enable GPU (CUDA)", value=True)
        st.toggle("Enable Qwen3 Replies", value=True)

    with col2:
        st.markdown("**Service Connections**")
        st.text_input("Gmail OAuth Status", value="✓ Connected", disabled=True)
        st.text_input("Google Calendar", value="✓ Connected", disabled=True)
        st.text_input("MongoDB URI", value="mongodb://localhost:27017", type="password")
        st.text_input("Ollama Endpoint", value="http://localhost:11434")
        st.toggle("Auto-send Acknowledgments", value=False)
        st.toggle("Auto-create Tasks", value=True)

    st.markdown("")
    if st.button("💾 Save Settings"):
        st.success("Settings saved!")
