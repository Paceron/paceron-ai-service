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
    assert RAG_PROMPT_VERSION == "rag@10"


def test_system_asks_to_close_the_tool_call():
    assert "Only after `</tool_call>` can you end your message." in system()


def test_system_forbids_inventing_and_markdown():
    s = system()
    assert "Never add screens, buttons" in s
    assert "no markdown" in s


def test_thinking_in_english():
    assert "`<thinking>`: always in English" in system()


def test_no_suggestions_when_not_found_and_always_spanish():
    s = system()
    assert "do not suggest where else to look" in s
    assert "even if the user writes in another language" in s


def test_terms_are_in_scope_and_search_before_refusing():
    s = system()
    assert "Terms and Conditions" in s
    assert "If you are not sure whether a request is about Paceron, call `search_docs` first" in s


def test_tool_names_are_not_tags():
    assert "never write the tool name as a tag" in system()


def test_refuse_is_never_used_to_answer():
    s = system()
    assert "Never use `refuse` to give an answer" in s


def test_feedback_is_on_topic_but_not_a_fact():
    s = system()
    assert "Feedback, suggestions or corrections about Paceron or about your answers are on-topic" in s
    assert "do not repeat their claim as a fact" in s


def test_terms_questions_search_the_terms():
    s = system()
    assert "what Paceron allows, forbids or is responsible for" in s
    assert "search the Terms and Conditions before you answer or refuse" in s


def test_thinking_limit_is_120_words():
    assert "(under 120 words)" in system()
