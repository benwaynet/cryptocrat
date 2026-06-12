"""Telegram notifier — fire-and-forget. Falls back to log if no token."""
from __future__ import annotations
import os
import asyncio
import logging
from typing import Optional
from telegram import Bot
from telegram.error import TelegramError

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None,
                 enabled: bool = True):
        self.enabled = enabled
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self._bot: Optional[Bot] = None
        if self.enabled and self.bot_token and self.chat_id:
            try:
                self._bot = Bot(token=self.bot_token)
                log.info(f"Telegram notifier enabled, chat_id={self.chat_id}")
            except Exception as e:
                log.warning(f"Telegram init failed: {e}; falling back to log-only")
                self._bot = None
        else:
            log.info("Telegram disabled (no token/chat_id); log-only mode")

    async def _send(self, text: str) -> bool:
        if not self._bot or not self.chat_id:
            log.info(f"[TG-stub] {text[:200]}")
            return False
        try:
            await self._bot.send_message(
                chat_id=self.chat_id, text=text,
                parse_mode="Markdown", disable_web_page_preview=True,
            )
            return True
        except TelegramError as e:
            log.error(f"Telegram send failed: {e}")
            return False

    def send(self, text: str) -> None:
        """Fire-and-forget sync wrapper."""
        if not self.enabled:
            return
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(self._send(text))
            else:
                loop.run_until_complete(self._send(text))
        except RuntimeError:
            # No event loop; create one
            asyncio.run(self._send(text))

    def send_sync(self, text: str) -> None:
        """Sync send for cron-style jobs."""
        if not self.enabled or not self._bot:
            log.info(f"[TG-stub] {text[:200]}")
            return
        try:
            asyncio.run(self._send(text))
        except Exception as e:
            log.error(f"Telegram sync send failed: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    n = Notifier(enabled=True)
    n.send_sync("🧪 *cryptocrat* test message from your bot. If you see this, Telegram wiring works.")
