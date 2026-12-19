"""Convierte trazas del agente en ejercicios SDFT.

Cada mensaje del asistente es un ejercicio: el prefijo es el system prompt más todo lo anterior,
y la demostración es ese mensaje (thinking + tool_call). En SDFT el maestro ve la demostración y
gradúa los tokens del alumno; no es SFT directo.

Búsquedas encadenadas (decisión de Juan, 2026-12-18):
- si al final se encontró la sección, queda solo la última búsqueda que la trajo;
- si no se encontró nada, quedan todos los intentos, para enseñar a insistir.
"""

from __future__ import annotations

import json
import re

from paceron_common.messages import Message

# Igual que el límite del system prompt (rag@9): un thinking más largo no sirve de demostración.
MAX_THINKING_WORDS = 120

_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.S)
_THINKING = re.compile(r"<thinking>(.*?)</thinking>", re.S)
_DOC = re.compile(r'<doc id="([^"]+)"')
# Un thinking que habla de una búsqueda anterior no tiene sentido si esa búsqueda se recortó.
_EARLIER = re.compile(
    r"\b(previous|earlier|again|still|another search|first search|second search|more specific"
    r"|didn't|did not|don't show|do not show|didn't find|not found yet|already searched)\b",
    re.I,
)


def tool_name(message: Message) -> str | None:
    m = _TOOL_CALL.search(message.get("content", ""))
    if not m:
        return None
    try:
        return json.loads(m.group(1)).get("name")
    except json.JSONDecodeError:
        return None


def thinking(message: Message) -> str:
    m = _THINKING.search(message.get("content", ""))
    return m.group(1).strip() if m else ""


def thinking_words(message: Message) -> int:
    return len(thinking(message).split())


def mentions_earlier_search(text: str) -> bool:
    return bool(_EARLIER.search(text))


def trim_turn(turn: list[Message], target: str | None, found: bool) -> tuple[list[Message], bool]:
    """Recorta las búsquedas fallidas de un turno (user + asistente/tool…). Devuelve (turno, se_recortó)."""
    searches = [i for i, m in enumerate(turn) if m["role"] == "assistant" and tool_name(m) == "search_docs"]
    if not found or len(searches) <= 1:
        return list(turn), False
    hits = [i for i in searches if i + 1 < len(turn) and (target is None or target in _DOC.findall(turn[i + 1]["content"]))]
    keep = hits[-1] if hits else searches[-1]
    drop = {j for i in searches if i != keep for j in (i, i + 1)}
    return [m for j, m in enumerate(turn) if j not in drop], True


def exercises(system: Message, turns: list[list[Message]]) -> list[dict]:
    """Un ejercicio por mensaje del asistente, con todo lo anterior (ya recortado) como prefijo."""
    history = [m for turn in turns for m in turn]
    return [
        {"prefix": [system, *history[:i]], "demo": m}
        for i, m in enumerate(history)
        if m["role"] == "assistant"
    ]
