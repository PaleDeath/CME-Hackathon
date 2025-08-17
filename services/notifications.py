from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None  # type: ignore


@dataclass
class NotificationConfig:
    slack_webhook_url: Optional[str] = None
    email_webhook_url: Optional[str] = None  # Use an email gateway/webhook


def send_slack(text: str, cfg: NotificationConfig) -> str:
    if not cfg.slack_webhook_url:
        return "[NOTIFY] Slack webhook not configured"
    if requests is None:
        return "[NOTIFY] requests not available; cannot send Slack message"
    try:
        resp = requests.post(cfg.slack_webhook_url, json={"text": text}, timeout=10)
        return f"[NOTIFY] Slack status: {resp.status_code}"
    except Exception as e:
        return f"[NOTIFY] Slack error: {e}"


def send_email(text: str, cfg: NotificationConfig) -> str:
    if not cfg.email_webhook_url:
        return "[NOTIFY] Email webhook not configured"
    if requests is None:
        return "[NOTIFY] requests not available; cannot send Email"
    try:
        resp = requests.post(cfg.email_webhook_url, data={"message": text}, timeout=10)
        return f"[NOTIFY] Email status: {resp.status_code}"
    except Exception as e:
        return f"[NOTIFY] Email error: {e}"

