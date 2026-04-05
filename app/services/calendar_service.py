"""
app/services/calendar_service.py
Google Calendar integration (FINAL FIXED VERSION)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pytz
from loguru import logger


class CalendarService:
    SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
    CREDENTIALS_FILE = Path("data/credentials.json")
    TOKEN_FILE = Path("data/calendar_token.json")

    def __init__(self):
        self._service = None
        self._try_auth()

    def _try_auth(self):
        try:
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build

            creds = None

            if self.TOKEN_FILE.exists():
                creds = Credentials.from_authorized_user_file(
                    str(self.TOKEN_FILE), self.SCOPES
                )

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
                self._service = build("calendar", "v3", credentials=creds)
                logger.info("✅ CalendarService: authenticated")

        except Exception as e:
            logger.warning(f"CalendarService: {e} — mock mode")

    async def create_event(
        self,
        title: str,
        date_str: Optional[str] = None,
        attendees: Optional[list[str]] = None,
        description: str = "",
        duration_minutes: int = 60,
    ) -> str:
        """Create a calendar event. Returns event ID."""

        # ✅ FIXED TIMEZONE (India)
        tz = pytz.timezone("Asia/Kolkata")

        start = self._parse_date(date_str) or (datetime.now() + timedelta(days=1))
        start = tz.localize(start)

        end = start + timedelta(minutes=duration_minutes)

        if not self._service:
            logger.info(f"[MOCK] Calendar event: '{title}' on {start}")
            return f"mock_event_{uuid.uuid4().hex[:8]}"

        event_body = {
            "summary": title,
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": "Asia/Kolkata",
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": "Asia/Kolkata",
            },
            "attendees": [{"email": a} for a in (attendees or [])],
            "reminders": {"useDefault": True},
        }

        event = (
            self._service.events()
            .insert(calendarId="primary", body=event_body, sendUpdates="all")
            .execute()
        )

        logger.success(f"📅 Event created: {event.get('htmlLink')}")
        return event["id"]

    @staticmethod
    def _parse_date(raw: Optional[str]) -> Optional[datetime]:
        """Basic date parser (can upgrade later to NLP parser)"""
        if not raw:
            return None

        formats = [
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%Y-%m-%d",
            "%B %d, %Y",
            "%b %d, %Y",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(raw.strip(), fmt)
            except ValueError:
                continue

        return None