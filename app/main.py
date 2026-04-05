"""
Autopilot Inbox Elite · main.py (FINAL AUTO MODE VERSION)
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

# Core components
from app.multimodal.layoutlm_model import LayoutLMDocumentProcessor
from app.nlp.email_classifier import EmailClassifier
from app.reasoning.cross_modal_reasoning import CrossModalReasoningEngine
from app.agents.elite_agent import EliteAgent

# Memory
from app.memory.vector_store import VectorStore
from app.memory.feedback_loop import FeedbackLoop

# Services
from app.services.gmail_service import GmailService
from app.services.calendar_service import CalendarService
from app.services.task_service import TaskService

# 🔥 NEW: Auto worker
from app.workers.email_worker import EmailWorker


# ─── Shared state ────────────────────────────────────────────────────────────
_SERVICES: dict[str, Any] = {}


# ─── Lifespan ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Autopilot Inbox — booting up")
    t0 = time.perf_counter()

    # ── ML MODELS ─────────────────────────────────────────────
    _SERVICES["doc_processor"] = LayoutLMDocumentProcessor()
    _SERVICES["email_classifier"] = EmailClassifier()

    # ── AGENT ────────────────────────────────────────────────
    _SERVICES["reasoning_engine"] = CrossModalReasoningEngine()
    _SERVICES["agent"] = EliteAgent(
        doc_processor=_SERVICES["doc_processor"],
        email_classifier=_SERVICES["email_classifier"],
        reasoning_engine=_SERVICES["reasoning_engine"],
    )

    # ── MEMORY ───────────────────────────────────────────────
    _SERVICES["vector_store"] = VectorStore()
    _SERVICES["feedback_loop"] = FeedbackLoop(_SERVICES["vector_store"])

    # ── EXTERNAL SERVICES ────────────────────────────────────
    _SERVICES["gmail"] = GmailService()
    _SERVICES["calendar"] = CalendarService()
    _SERVICES["tasks"] = TaskService()

    # ── AUTO MODE WORKER (🔥 MAIN ADDITION) ─────────────────
    worker = EmailWorker(_SERVICES)
    asyncio.create_task(worker.run())

    logger.info(f"✅ All services ready in {time.perf_counter() - t0:.2f}s")
    app.state.services = _SERVICES

    yield

    logger.info("🛑 Shutting down Autopilot Inbox")

    # Save memory
    try:
        _SERVICES["vector_store"].save()
    except Exception as e:
        logger.warning(f"Vector store save failed: {e}")


# ─── App factory ─────────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    app = FastAPI(
        title="Autopilot Inbox Elite",
        version="1.0.0",
        description=(
            "Multimodal AI email agent — LayoutLMv3 × NLP × "
            "Reasoning → Auto Actions"
        ),
        lifespan=lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request timing ───────────────────────────────────────
    @app.middleware("http")
    async def add_process_time(request: Request, call_next):
        t = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time"] = f"{(time.perf_counter() - t)*1000:.1f}ms"
        return response

    # ── Global error handler ─────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(f"Unhandled error on {request.url}: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": str(exc), "type": type(exc).__name__},
        )

    # ── Routers ──────────────────────────────────────────────
    from app.api.process import router as process_router
    from app.api.feedback import router as feedback_router
    from app.api.health import router as health_router
    from app.api.insights import router as insights_router

    app.include_router(process_router, prefix="/api/v1/process", tags=["Processing"])
    app.include_router(feedback_router, prefix="/api/v1/feedback", tags=["Feedback"])
    app.include_router(insights_router, prefix="/api/v1/insights", tags=["Insights"])
    app.include_router(health_router, prefix="/health", tags=["Health"])

    # ── Root ─────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return {"service": "autopilot-inbox-elite", "status": "running"}

    return app


# ─── App instance ────────────────────────────────────────────────────────────
app = create_app()


# ─── Run locally ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True, workers=1)