from pathlib import Path

from paceron_harness.rag.corpus import load_corpus
from paceron_harness.rag.prompt import RAG_PROMPT_VERSION, rag_system

FIXTURE = Path(__file__).parent / "fixtures" / "corpus_mini"


def system() -> str:
    return rag_system(load_corpus(FIXTURE))


def test_system_includes_paceron():
    assert "Paceron es una app para correr en equipo." in system()


def test_system_lists_tools_and_format():
    s = system()
    for word in ("search_docs", "respond", "refuse", "close_chat", "<thinking>", "<tool_call>", "<context>", "<query>", "<tool_response>"):
        assert word in s, word


def test_system_has_no_placeholders_or_distillation():
    s = system().lower()
    assert "{paceron}" not in s
    for word in ("distill", "7b", "teacher", "student"):
        assert word not in s


def test_prompt_version():
    assert RAG_PROMPT_VERSION == "rag@3"


def test_system_forbids_inventing_and_markdown():
    s = system()
    assert "Never add screens, buttons" in s
    assert "no markdown" in s


def test_thinking_in_english():
    assert "`<thinking>`: always in English" in system()
