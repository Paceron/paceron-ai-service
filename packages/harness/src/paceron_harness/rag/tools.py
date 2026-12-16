"""Herramientas del harness RAG."""

from __future__ import annotations

from collections.abc import Iterable

from paceron_common.output_format import FormatError
from paceron_harness.rag.corpus import Corpus
from paceron_harness.rag.index import Index, format_results

MAX_QUERY_CHARS = 300


def _non_empty_str(arguments: dict, key: str, tool: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise FormatError(f'{tool} needs a non-empty string "{key}"')
    return value


class SearchDocs:
    name = "search_docs"
    final = False

    def __init__(self, index: Index, corpus: Corpus, roles: Iterable[str]):
        self.index = index
        self.corpus = corpus
        self.roles = tuple(roles)  # de la sesión, nunca del texto del usuario

    def validate(self, arguments: dict) -> None:
        query = _non_empty_str(arguments, "query", self.name)
        if len(query) > MAX_QUERY_CHARS:
            raise FormatError(f'search_docs "query" must have at most {MAX_QUERY_CHARS} characters')

    def run(self, arguments: dict) -> str:
        return format_results(self.index.search(arguments["query"], self.roles), self.corpus)


class Respond:
    name = "respond"
    final = True

    def validate(self, arguments: dict) -> None:
        _non_empty_str(arguments, "text", self.name)

    def run(self, arguments: dict) -> str:  # pragma: no cover - las finales no se ejecutan
        raise NotImplementedError


class Refuse:
    name = "refuse"
    final = True

    def validate(self, arguments: dict) -> None:
        _non_empty_str(arguments, "message", self.name)
        if not isinstance(arguments.get("close_chat"), bool):
            raise FormatError('refuse needs a boolean "close_chat" (true or false, without quotes)')

    def run(self, arguments: dict) -> str:  # pragma: no cover
        raise NotImplementedError
