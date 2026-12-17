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


_TOOL_AS_TAG = re.compile(r"<(search_docs|respond|refuse)>")


def parse_response(text: str) -> ModelResponse:
    # Los motivos vuelven al modelo dentro de <format_error>, por eso van en inglés.
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        if m := _TOOL_AS_TAG.search(text):
            raise FormatError(
                f'Do not use <{m.group(1)}> as a tag. Write <tool_call> with the JSON '
                f'{{"name": "{m.group(1)}", "arguments": {{...}}}} inside'
            )
        raise FormatError("There must be exactly one <tool_call>")
    if text.count("<thinking>") != 1 or text.count("</thinking>") != 1:
        raise FormatError("There must be exactly one <thinking> before the <tool_call>")

    m = _PATTERN.match(text)
    if m is None:
        raise FormatError("Only one <thinking> followed by one <tool_call> is allowed, with no text outside them")

    thinking = m.group(1).strip()
    if not thinking:
        raise FormatError("The <thinking> is empty")

    try:
        payload = json.loads(m.group(2))
    except json.JSONDecodeError as e:
        raise FormatError(f"The <tool_call> JSON is invalid: {e.msg}") from None

    if not isinstance(payload, dict):
        raise FormatError("The <tool_call> must be a JSON object")
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise FormatError('The <tool_call> is missing "name"')
    arguments = payload.get("arguments", {})
    if not isinstance(arguments, dict):
        raise FormatError('"arguments" must be a JSON object')

    return ModelResponse(thinking=thinking, call=ToolCall(name=name, arguments=arguments))


def render_response(r: ModelResponse) -> str:
    payload = json.dumps(
        {"name": r.call.name, "arguments": r.call.arguments},
        ensure_ascii=False,
        separators=(", ", ": "),
    )
    return f"<thinking>{r.thinking}</thinking>\n<tool_call>\n{payload}\n</tool_call>"
