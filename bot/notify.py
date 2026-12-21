"""Уведомления в Telegram о сделках и ошибках.

Включаются, если в .env заданы TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID.
Сбой отправки никогда не роняет бота — только пишет предупреждение в лог.
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None, session=None):
        self.token = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID")
        self.session = session or requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        try:
            r = self.session.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json={"chat_id": self.chat_id, "text": text[:4000]},
                timeout=10,
            )
            if r.status_code != 200:
                log.warning("Telegram ответил %s", r.status_code)
                return False
            return True
        except requests.RequestException as e:
            log.warning("Не удалось отправить в Telegram: %s", type(e).__name__)
            return False
