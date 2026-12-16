"""Agente RAG: responde dudas sobre cómo usar la app buscando en el corpus."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from paceron_common.messages import Message
from paceron_common.tokens import count_messages
from paceron_engine.clients import ChatClient
from paceron_harness.agent import Agent
from paceron_harness.context import User, user_message
from paceron_harness.rag.corpus import Corpus
from paceron_harness.rag.index import Index
from paceron_harness.rag.prompt import rag_system
from paceron_harness.rag.tools import Refuse, Respond, SearchDocs

TOO_LONG_TEXT = "La conversación se hizo muy larga. Abrí un chat nuevo para seguir."

Status = Literal["answered", "refused", "closed", "error"]


@dataclass
class RagResult:
    status: Status
    text: str
    messages: list[Message] = field(default_factory=list)
    error: str | None = None


class RagAgent:
    def __init__(
        self,
        index: Index,
        corpus: Corpus,
        client: ChatClient,
        *,
        retry_format: bool = True,
        temperature: float = 0.0,
        prompt_budget: int = 15360,
        max_output_tokens: int = 1024,
        count: Callable[[list[Message]], int] = count_messages,
    ):
        self.index = index
        self.corpus = corpus
        self.client = client
        self.system = rag_system(corpus)
        self.options = dict(
            retry_format=retry_format,
            temperature=temperature,
            prompt_budget=prompt_budget,
            max_output_tokens=max_output_tokens,
            count=count,
        )

    def reply(self, user: User, history: list[Message], text: str, now: datetime) -> RagResult:
        tools = [SearchDocs(self.index, self.corpus, user.roles), Respond(), Refuse()]
        agent = Agent(self.client, tools, **self.options)
        formatted = user_message(user, now, text)
        turn = agent.turn(self.system, history, formatted)
        messages = [{"role": "user", "content": formatted}, *turn.messages]

        if turn.error == "context_too_long":
            return RagResult("closed", TOO_LONG_TEXT, messages, turn.error)
        if turn.error is not None or turn.final is None:
            return RagResult("error", "", messages, turn.error or "no_final")

        args = turn.final.arguments
        if turn.final.name == "respond":
            return RagResult("answered", args["text"], messages)
        status: Status = "closed" if args["close_chat"] else "refused"
        return RagResult(status, args["message"], messages)
