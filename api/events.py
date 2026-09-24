"""Non-blocking live event fan-out for WebSocket clients."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


class EventManager:
    """Broadcast events to subscribers without blocking producers."""

    def __init__(self) -> None:
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        message = {"type": event_type, **payload}
        for cb in list(self._subscribers):
            try:
                cb(message)
            except Exception:
                # Slow or broken clients must not break runs
                continue

    async def publish_async(self, event_type: str, payload: dict[str, Any]) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.publish, event_type, payload)
