"""Formato de cada mensaje del modelo: un <thinking> y exactamente un <tool_call>.

Lo usan todos los harness, sea cual sea el modelo (DeepSeek, Qwen local, etc.), así
las trazas de entrenamiento y las respuestas en producción tienen el mismo texto.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_PATTERN = re.compile(
    r"^\s*<thinking>(.+?)</thinking>\s*<tool_call>\s*(\{.*\})\s*</tool_call>\s*$",
    re.DOTALL,
)


class FormatError(Exception):
    """La salida del modelo no respeta el formato. `reason` sirve para pedirle que lo corrija."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    thinking: str
    call: ToolCall


def parse_response(text: str) -> ModelResponse:
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        raise FormatError("Tiene que haber exactamente un <tool_call>")
    if text.count("<thinking>") != 1 or text.count("</thinking>") != 1:
        raise FormatError("Tiene que haber exactamente un <thinking> antes del <tool_call>")

    m = _PATTERN.match(text)
    if m is None:
        raise FormatError("Solo se permite un <thinking> seguido de un <tool_call>, sin texto afuera")

    thinking = m.group(1).strip()
    if not thinking:
        raise FormatError("El <thinking> está vacío")

    try:
        payload = json.loads(m.group(2))
    except json.JSONDecodeError as e:
        raise FormatError(f"El JSON del <tool_call> es inválido: {e.msg}") from None

    if not isinstance(payload, dict):
        raise FormatError("El <tool_call> tiene que ser un objeto JSON")
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise FormatError('Falta "name" en el <tool_call>')
    arguments = payload.get("arguments", {})
    if not isinstance(arguments, dict):
        raise FormatError('"arguments" tiene que ser un objeto JSON')

    return ModelResponse(thinking=thinking, call=ToolCall(name=name, arguments=arguments))


def render_response(r: ModelResponse) -> str:
    payload = json.dumps(
        {"name": r.call.name, "arguments": r.call.arguments},
        ensure_ascii=False,
        separators=(", ", ": "),
    )
    return f"<thinking>{r.thinking}</thinking>\n<tool_call>\n{payload}\n</tool_call>"
