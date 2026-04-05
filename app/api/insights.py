"""
app/api/insights.py
GET /api/v1/insights/ — query memory for similar emails and pattern analysis
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter()


class SimilarEmailsRequest(BaseModel):
    query: str
    k: int = 5
    filter_source: Optional[str] = None
    min_score: float = 0.3


@router.post("/similar/")
async def find_similar_emails(request: Request, payload: SimilarEmailsRequest):
    """Find semantically similar emails from memory."""
    services = request.app.state.services
    vector_store = services["vector_store"]

    results = vector_store.search(
        query=payload.query,
        k=payload.k,
        filter_source=payload.filter_source,
        min_score=payload.min_score,
    )

    return {
        "query": payload.query,
        "results": [
            {
                "id": r.record.id,
                "score": round(r.score, 4),
                "distance": round(r.distance, 4),
                "metadata": r.record.metadata,
            }
            for r in results
        ],
    }


@router.get("/patterns/")
async def get_patterns(request: Request):
    """Return feedback correction patterns for dashboard display."""
    services = request.app.state.services
    feedback_loop = services["feedback_loop"]
    stats = feedback_loop.stats()

    return {
        "error_rate": stats["error_rate"],
        "total_processed": stats["total_feedback"],
        "total_corrections": stats["total_corrections"],
        "intent_confusion": stats["intent_correction_patterns"],
        "priority_confusion": stats["priority_correction_patterns"],
    }


@router.get("/memory/stats/")
async def memory_stats(request: Request):
    """Return vector store statistics."""
    services = request.app.state.services
    return services["vector_store"].stats()
