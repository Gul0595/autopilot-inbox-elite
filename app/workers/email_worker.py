"""
Autopilot Inbox — Email Worker (PRODUCTION SAFE FINAL)

✔ Async EliteAgent pipeline
✔ Smart filtering
✔ Gmail integration
✔ Persistent deduplication (FILE-BASED)
✔ Prevents duplicate events permanently
✔ Marks emails as read
✔ Production-safe loop
"""

import asyncio
import json
from pathlib import Path
from loguru import logger

from app.agents.elite_agent import IncomingEmail


class EmailWorker:
    MEMORY_FILE = Path("data/processed_emails.json")

    def __init__(self, services):
        self.gmail = services["gmail"]
        self.agent = services["agent"]
        self.processed_ids = self._load_memory()

    def _load_memory(self):
        if self.MEMORY_FILE.exists():
            try:
                return set(json.loads(self.MEMORY_FILE.read_text()))
            except:
                return set()
        return set()

    def _save_memory(self):
        self.MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.MEMORY_FILE.write_text(json.dumps(list(self.processed_ids)))

    async def run(self):
        logger.info("🚀 Auto Email Worker Started")

        while True:
            try:
                emails = await self.gmail.fetch_unread()

                if not emails:
                    logger.debug("📭 No unread emails")

                for email in emails:
                    msg_id = email["id"]

                    # ✅ PERSISTENT DUPLICATE CHECK
                    if msg_id in self.processed_ids:
                        continue

                    subject = email.get("subject", "")
                    body = email.get("body", "")
                    sender = email.get("sender", "")
                    thread_id = email.get("thread_id")

                    logger.info(f"📩 Processing: {subject}")

                    incoming = IncomingEmail(
                        subject=subject,
                        body=body,
                        sender=sender,
                        thread_id=thread_id,
                    )

                    # 🧠 AI processing
                    response = await self.agent.process(incoming)
                    classified = response.classified_email

                    # 🔥 FILTERING

                    if not classified:
                        logger.info("⏭️ Skipped: no classification")
                        self.gmail.mark_as_read(msg_id)
                        self.processed_ids.add(msg_id)
                        self._save_memory()
                        continue

                    if classified.intent == "meeting_request":
                        logger.info("📅 Meeting detected — processing")

                    elif classified.intent in ["invoice", "payment"] and classified.priority in ["high", "urgent"]:
                        logger.info("💰 Important financial email — processing")

                    else:
                        logger.info(f"⏭️ Skipped: {classified.intent} ({classified.priority})")
                        self.gmail.mark_as_read(msg_id)

                        # ✅ SAVE even skipped ones
                        self.processed_ids.add(msg_id)
                        self._save_memory()
                        continue

                    # 📤 Send reply
                    if response.generated_reply:
                        await self.gmail.send_reply(
                            thread_id=thread_id,
                            to=sender,
                            subject=response.draft_subject or f"Re: {subject}",
                            body=response.generated_reply,
                        )
                        logger.info(f"📤 Reply sent to {sender}")

                    # ✅ Mark as read
                    self.gmail.mark_as_read(msg_id)

                    # ✅ SAVE processed ID
                    self.processed_ids.add(msg_id)
                    self._save_memory()

            except Exception as e:
                logger.error(f"❌ Worker error: {e}")

            await asyncio.sleep(10)