"""Bucle de agente común a todos los harness.

Cada llamada al modelo devuelve un <thinking> y un <tool_call>. Las herramientas intermedias
(p. ej. search_docs) se ejecutan y su resultado vuelve como mensaje `tool`; una herramienta
final (respond, refuse) termina el turno.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from paceron_common.messages import Message
from paceron_common.output_format import FormatError, ToolCall, parse_response
from paceron_common.tokens import count_messages
from paceron_engine.clients import ChatClient

TOOL_LIMIT_MESSAGE = "Limit of 3 tools reached. Respond with what you have or refuse."
_THINKING = re.compile(r"<thinking>.*?</thinking>\s*", re.DOTALL)


class Tool(Protocol):
    name: str
    final: bool

    def validate(self, arguments: dict) -> None:
        """Lanza FormatError si los argumentos no sirven."""
        ...

    def run(self, arguments: dict) -> str:
        """Solo para herramientas intermedias: devuelve el texto del mensaje `tool`."""
        ...


@dataclass
class TurnResult:
    messages: list[Message] = field(default_factory=list)
    final: ToolCall | None = None
    error: str | None = None


def strip_thinking(content: str) -> str:
    return _THINKING.sub("", content, count=1)


def _split_turns(history: list[Message]) -> list[list[Message]]:
    turns: list[list[Message]] = []
    for m in history:
        if m["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(m)
    return turns


def history_for_model(
    history: list[Message], budget: int, count: Callable[[list[Message]], int] = count_messages
) -> list[Message]:
    """Historial listo para el modelo, recortado en tres pasos hasta que entre en `budget`.

    1. Tal cual: si el modelo ve sus respuestas anteriores sin <thinking>, las imita y deja de
       escribirlo (pasó con DeepSeek), así que solo se saca cuando hace falta.
    2. Sin los <thinking> de los turnos anteriores.
    3. Además, sin los turnos más viejos.
    """
    full = [dict(m) for m in history]
    if count(full) <= budget:
        return full
    cleaned = [
        {**m, "content": strip_thinking(m["content"])} if m["role"] == "assistant" else m for m in full
    ]
    turns = _split_turns(cleaned)
    sizes = [count(t) for t in turns]
    total = sum(sizes)
    start = 0
    while start < len(turns) and total > budget:
        total -= sizes[start]
        start += 1
    return [m for t in turns[start:] for m in t]


class Agent:
    def __init__(
        self,
        client: ChatClient,
        tools: list[Tool],
        *,
        max_intermediate: int = 3,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        retry_format: bool = True,
        prompt_budget: int = 15360,
        count: Callable[[list[Message]], int] = count_messages,
    ):
        self.client = client
        self.tools = {t.name: t for t in tools}
        self.max_intermediate = max_intermediate
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.retry_format = retry_format
        self.prompt_budget = prompt_budget
        self.count = count

    def turn(self, system: str, history: list[Message], user_message: str) -> TurnResult:
        current: list[Message] = [{"role": "user", "content": user_message}]
        result = TurnResult()
        intermediates = 0
        limit_warned = False

        while True:
            prompt = self._prompt(system, history, current)
            if prompt is None:
                result.error = "context_too_long"
                return result

            text = self._complete(prompt)
            try:
                response, tool = self._parse(text)
            except FormatError as e:
                if not self.retry_format:
                    result.error = "format"
                    return result
                # Un reintento por llamada. El intento fallido y el aviso solo viven en esta
                # llamada: no van al historial.
                retry = [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"<format_error>{e.reason}. Reply with one <thinking> "
                        "and exactly one <tool_call>.</format_error>",
                    },
                ]
                prompt = self._prompt(system, history, current + retry)
                if prompt is None:
                    result.error = "context_too_long"
                    return result
                text = self._complete(prompt)
                try:
                    response, tool = self._parse(text)
                except FormatError:
                    result.error = "format"
                    return result

            assistant = {"role": "assistant", "content": text}
            current.append(assistant)
            result.messages.append(assistant)

            if tool.final:
                result.final = response.call
                return result

            if intermediates >= self.max_intermediate:
                if limit_warned:
                    result.error = "tool_limit"
                    return result
                limit_warned = True
                tool_msg = {"role": "tool", "content": TOOL_LIMIT_MESSAGE}
            else:
                intermediates += 1
                tool_msg = {"role": "tool", "content": tool.run(response.call.arguments)}
            current.append(tool_msg)
            result.messages.append(tool_msg)

    def _complete(self, prompt: list[Message]) -> str:
        return self.client.complete(
            prompt, max_tokens=self.max_output_tokens, temperature=self.temperature, top_p=self.top_p
        ).text

    def _parse(self, text: str) -> tuple:
        response = parse_response(text)
        tool = self.tools.get(response.call.name)
        if tool is None:
            raise FormatError(f"Unknown tool {response.call.name!r}; use one of {', '.join(self.tools)}")
        tool.validate(response.call.arguments)
        return response, tool

    def _prompt(self, system: str, history: list[Message], current: list[Message]) -> list[Message] | None:
        head = [{"role": "system", "content": system}]
        budget = self.prompt_budget - self.count(head) - self.count(current)
        if budget < 0:
            return None
        return head + history_for_model(history, budget, self.count) + current
