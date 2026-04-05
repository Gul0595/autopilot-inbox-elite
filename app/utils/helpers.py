"""
app/utils/helpers.py
Shared utility functions used across modules.
"""

from __future__ import annotations

import hashlib
import re
import time
from functools import wraps
from typing import Any, Callable

from loguru import logger


def timeit(func: Callable) -> Callable:
    """Decorator: logs execution time of any function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - t) * 1000
        logger.debug(f"{func.__name__} completed in {elapsed:.1f}ms")
        return result
    return wrapper


def async_timeit(func: Callable) -> Callable:
    """Async version of timeit."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        t = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = (time.perf_counter() - t) * 1000
        logger.debug(f"{func.__name__} completed in {elapsed:.1f}ms")
        return result
    return wrapper


def hash_text(text: str) -> str:
    """SHA-256 hash of text for deduplication keys."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def truncate(text: str, max_len: int = 200, suffix: str = "…") -> str:
    """Truncate text to max_len chars."""
    return text[:max_len] + suffix if len(text) > max_len else text


def extract_emails_from_text(text: str) -> list[str]:
    """Extract all email addresses from a string."""
    return re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)


def clean_amount(raw: str) -> float | None:
    """Parse a currency string to float."""
    cleaned = re.sub(r"[^\d.]", "", raw.replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return None


def safe_json(obj: Any) -> Any:
    """Make an object JSON-serializable (handles sets, bytes, etc.)."""
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)
