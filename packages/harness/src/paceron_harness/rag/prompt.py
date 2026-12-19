"""System prompt del harness RAG."""

from __future__ import annotations

from importlib.resources import files

from paceron_harness.rag.corpus import Corpus

# Subir cada vez que cambia prompts/system.md: queda en cada traza.
RAG_PROMPT_VERSION = "rag@10"


def rag_system(corpus: Corpus) -> str:
    template = files("paceron_harness.rag").joinpath("prompts/system.md").read_text(encoding="utf-8")
    return template.replace("{paceron}", corpus.paceron).strip()
