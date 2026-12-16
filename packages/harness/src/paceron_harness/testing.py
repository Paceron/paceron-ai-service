"""Ayudas para tests y simulaciones: un cliente con respuestas guionadas."""

from __future__ import annotations

import json

from paceron_engine.clients import Completion


class ScriptedClient:
    """Cliente falso: devuelve las respuestas en orden y guarda los mensajes que recibió."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, max_tokens, temperature, top_p=1.0):
        self.calls.append([dict(m) for m in messages])
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return Completion(text=r, tokens_in=0, tokens_out=0, cost_usd=None, model="fake")

    def healthy(self) -> bool:
        return True


def call(name: str, thinking: str = "Pienso.", **arguments) -> str:
    """Arma una salida válida del modelo."""

    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(", ", ": "))
    return f"<thinking>{thinking}</thinking>\n<tool_call>\n{payload}\n</tool_call>"
