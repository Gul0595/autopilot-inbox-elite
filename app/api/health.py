"""
app/api/health.py
GET /health/ — system health check
"""

from __future__ import annotations

import time

import torch
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/")
async def health(request: Request):
    services = getattr(request.app.state, "services", {})
    vector_store = services.get("vector_store")

    return {
        "status": "healthy",
        "timestamp": time.time(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            if torch.cuda.is_available() else None
        ),
        "services": {
            "agent": "agent" in services,
            "doc_processor": "doc_processor" in services,
            "email_classifier": "email_classifier" in services,
            "reasoning_engine": "reasoning_engine" in services,
            "vector_store": "vector_store" in services,
            "feedback_loop": "feedback_loop" in services,
        },
        "vector_store_stats": vector_store.stats() if vector_store else {},
    }


@router.get("/ready/")
async def readiness(request: Request):
    """Kubernetes-style readiness probe."""
    services = getattr(request.app.state, "services", {})
    required = ["agent", "email_classifier", "reasoning_engine"]
    ready = all(k in services for k in required)
    return {"ready": ready}
