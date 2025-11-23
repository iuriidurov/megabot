from __future__ import annotations

from typing import List, Sequence

from sqlalchemy import select

from .database import SessionLocal
from .models import ConversationMessage


class HistoryRepository:
    def __init__(self, limit: int = 20):
        self._limit = limit

    async def add_message(self, chat_id: str, role: str, content: str) -> None:
        async with SessionLocal() as session:
            session.add(ConversationMessage(chat_id=chat_id, role=role, content=content))
            await session.commit()

    async def get_recent_messages(self, chat_id: str, limit: int | None = None) -> List[ConversationMessage]:
        records_to_fetch = limit or self._limit
        async with SessionLocal() as session:
            result = await session.execute(
                select(ConversationMessage)
                .where(ConversationMessage.chat_id == chat_id)
                .order_by(ConversationMessage.id.desc())
                .limit(records_to_fetch)
            )
            rows: Sequence[ConversationMessage] = result.scalars().all()
        return list(reversed(rows))

