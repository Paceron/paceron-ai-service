"""Bloque de contexto que acompaña cada mensaje del usuario (lo usan todos los harness)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

TIMEZONE = "America/Argentina/Cordoba"


@dataclass(frozen=True)
class User:
    name: str
    roles: tuple[str, ...]
    timezone: str = TIMEZONE


def _escape(text: str) -> str:
    """El usuario no puede abrir ni cerrar tags: `<` y `>` pasan a comillas angulares."""
    return text.replace("<", "‹").replace(">", "›")


def user_message(user: User, now: datetime, text: str) -> str:
    date = now.astimezone(ZoneInfo(user.timezone)).strftime("%Y-%m-%d %H:%M")
    return (
        "<context>\n"
        f"user: {_escape(user.name)}\n"
        f"roles: {', '.join(user.roles)}\n"
        f"date: {date} ({user.timezone})\n"
        "</context>\n"
        "<query>\n"
        f"{_escape(text)}\n"
        "</query>"
    )
