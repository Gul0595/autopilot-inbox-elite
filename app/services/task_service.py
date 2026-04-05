"""
app/services/task_service.py
Task creation service — pluggable backend (MongoDB local, Notion, Jira).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from loguru import logger


class TaskService:
    """
    Creates tasks in the configured backend.
    Defaults to local MongoDB. Can be extended for Notion/Jira via env vars.
    """

    def __init__(self):
        self._backend = self._detect_backend()
        self._db = None
        if self._backend == "mongodb":
            self._init_mongo()

    async def create_task(
        self,
        title: str,
        description: str = "",
        due_date: Optional[str] = None,
        priority: str = "medium",
        labels: Optional[list[str]] = None,
        assignee: Optional[str] = None,
    ) -> str:
        """Create task in backend. Returns task ID."""
        task_id = str(uuid.uuid4())
        task = {
            "id": task_id,
            "title": title,
            "description": description,
            "due_date": due_date,
            "priority": priority,
            "labels": labels or [],
            "assignee": assignee,
            "status": "open",
            "created_at": datetime.utcnow().isoformat(),
            "source": "autopilot-inbox",
        }

        if self._backend == "mongodb" and self._db:
            await self._db["tasks"].insert_one(task)
            logger.info(f"Task created in MongoDB: {task_id}")
        elif self._backend == "notion":
            task_id = await self._create_notion_task(task)
        else:
            logger.info(f"[MOCK] Task: '{title}' priority={priority} due={due_date}")

        return task_id

    async def list_tasks(self, status: str = "open", limit: int = 20) -> list[dict]:
        if self._backend == "mongodb" and self._db:
            cursor = self._db["tasks"].find({"status": status}).limit(limit)
            return await cursor.to_list(length=limit)
        return []

    # ── Backend detection ─────────────────────────────────────────────────────

    @staticmethod
    def _detect_backend() -> str:
        import os
        if os.getenv("NOTION_TOKEN"):
            return "notion"
        if os.getenv("MONGODB_URI"):
            return "mongodb"
        return "mock"

    def _init_mongo(self):
        import os
        try:
            import motor.motor_asyncio as motor
            uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
            client = motor.AsyncIOMotorClient(uri)
            self._db = client["autopilot_inbox"]
            logger.info("TaskService: MongoDB connected")
        except Exception as e:
            logger.warning(f"MongoDB unavailable: {e}")

    async def _create_notion_task(self, task: dict) -> str:
        import os, httpx
        token = os.getenv("NOTION_TOKEN")
        db_id = os.getenv("NOTION_DATABASE_ID")
        headers = {
            "Authorization": f"Bearer {token}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }
        body = {
            "parent": {"database_id": db_id},
            "properties": {
                "Name": {"title": [{"text": {"content": task["title"]}}]},
                "Priority": {"select": {"name": task["priority"].capitalize()}},
                "Status": {"select": {"name": "Open"}},
            },
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://api.notion.com/v1/pages", headers=headers, json=body
            )
            resp.raise_for_status()
            return resp.json()["id"]
