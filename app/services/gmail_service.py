"""
Gmail API service — production-ready version
Handles OAuth, fetching unread emails, sending replies, and marking as read.
"""

from __future__ import annotations

import base64
from email.mime.text import MIMEText
from pathlib import Path
from typing import Optional, List, Dict

from loguru import logger


class GmailService:
    SCOPES = [
        "https://www.googleapis.com/auth/gmail.modify",
        "https://www.googleapis.com/auth/gmail.send",
    ]

    CREDENTIALS_FILE = Path("data/credentials.json")
    TOKEN_FILE = Path("data/token.json")

    def __init__(self):
        self._service = None
        self._try_auth()

    # ─────────────────────────────────────────────────────────────
    # AUTH
    # ─────────────────────────────────────────────────────────────
    def _try_auth(self):
        try:
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build

            creds = None

            # Load token
            if self.TOKEN_FILE.exists():
                creds = Credentials.from_authorized_user_file(
                    str(self.TOKEN_FILE), self.SCOPES
                )

            # Refresh or login
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                elif self.CREDENTIALS_FILE.exists():
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(self.CREDENTIALS_FILE), self.SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                    self.TOKEN_FILE.write_text(creds.to_json())

            if creds:
                self._service = build("gmail", "v1", credentials=creds)
                logger.info("✅ GmailService: authenticated successfully")
            else:
                logger.warning("⚠ GmailService: no credentials — mock mode")

        except Exception as e:
            logger.error(f"❌ GmailService auth failed: {e}")
            self._service = None

    # ─────────────────────────────────────────────────────────────
    # FETCH UNREAD EMAILS
    # ─────────────────────────────────────────────────────────────
    async def fetch_unread(self, max_results: int = 5) -> List[Dict]:
        if not self._service:
            return []

        try:
            results = (
                self._service.users()
                .messages()
                .list(userId="me", q="is:unread", maxResults=max_results)
                .execute()
            )

            messages = results.get("messages", [])
            emails = []

            for msg in messages:
                detail = (
                    self._service.users()
                    .messages()
                    .get(userId="me", id=msg["id"], format="full")
                    .execute()
                )

                parsed = self._parse_message(detail)
                emails.append(parsed)

            return emails

        except Exception as e:
            logger.error(f"❌ Fetch error: {e}")
            return []

    # ─────────────────────────────────────────────────────────────
    # SEND REPLY
    # ─────────────────────────────────────────────────────────────
    async def send_reply(
        self,
        thread_id: str,
        to: str,
        subject: str,
        body: str,
    ) -> Optional[str]:

        if not self._service:
            logger.info(f"[MOCK] Would send reply to {to}")
            return None

        try:
            message = MIMEText(body)
            message["to"] = to
            message["subject"] = subject

            raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

            sent = (
                self._service.users()
                .messages()
                .send(
                    userId="me",
                    body={
                        "raw": raw,
                        "threadId": thread_id,
                    },
                )
                .execute()
            )

            logger.info(f"📤 Reply sent to {to}")
            return sent.get("id")

        except Exception as e:
            logger.error(f"❌ Send error: {e}")
            return None

    # ─────────────────────────────────────────────────────────────
    # MARK EMAIL AS READ (CRITICAL)
    # ─────────────────────────────────────────────────────────────
    def mark_as_read(self, message_id: str):
        if not self._service:
            return

        try:
            (
                self._service.users()
                .messages()
                .modify(
                    userId="me",
                    id=message_id,
                    body={"removeLabelIds": ["UNREAD"]},
                )
                .execute()
            )
            logger.info(f"✅ Marked as read: {message_id}")

        except Exception as e:
            logger.error(f"❌ Mark read error: {e}")

    # ─────────────────────────────────────────────────────────────
    # PARSE EMAIL
    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _parse_message(msg: dict) -> dict:
        headers = {
            h["name"]: h["value"]
            for h in msg["payload"].get("headers", [])
        }

        body = ""

        payload = msg.get("payload", {})

        if payload.get("body", {}).get("data"):
            body = base64.urlsafe_b64decode(
                payload["body"]["data"]
            ).decode("utf-8", errors="replace")

        elif "parts" in payload:
            for part in payload["parts"]:
                if part.get("mimeType") == "text/plain":
                    data = part.get("body", {}).get("data")
                    if data:
                        body = base64.urlsafe_b64decode(data).decode(
                            "utf-8", errors="replace"
                        )

        return {
            "id": msg["id"],
            "thread_id": msg.get("threadId"),
            "subject": headers.get("Subject", ""),
            "sender": headers.get("From", ""),
            "body": body,
        }