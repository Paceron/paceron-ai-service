import re

import pytest

from paceron_common.guardrails import (
    BANNED_TEXTS,
    FORMAT_GBNF,
    FORMAT_REGEX,
    blocked,
)
from paceron_common.output_format import ModelResponse, ToolCall, parse_response, render_response

VALID = render_response(ModelResponse("User asks how to pay.", ToolCall("search_docs", {"query": "pagar cuota"})))


def test_before_closing_thinking_neither_tool_call_nor_end():
    assert blocked("") == {"eos", "tool_open"}
    assert blocked("<thinking>\nThe user wants") == {"eos", "tool_open"}


def test_inside_tool_call_the_conversation_cannot_end():
    assert blocked('<thinking>x</thinking>\n<tool_call>\n{"name": "respond"') == {"eos"}


def test_between_thinking_and_tool_call_it_cannot_end():
    assert blocked("<thinking>x</thinking>\n") == {"eos"}


def test_after_closing_tool_call_nothing_is_blocked():
    assert blocked(VALID) == set()


def test_ronaldo_is_banned():
    assert " Ronaldo" in BANNED_TEXTS


@pytest.mark.parametrize("text", [
    VALID,
    '<thinking>\nRefuse.\n</thinking>\n<tool_call>\n{"name": "refuse", "arguments": {"close_chat": true}}\n</tool_call>',
])
def test_regex_accepts_what_the_parser_accepts(text):
    parse_response(text)
    assert re.fullmatch(FORMAT_REGEX, text)


@pytest.mark.parametrize("text", [
    '<thinking>x</thinking>\n Ronaldo\n{"name": "respond", "arguments": {}}\n</tool_call>',
    '<thinking>x</thinking>\n<tool_call>\n{"name": "respond", "arguments": {}}',
    '<thinking>x <tool_call>\n{"name": "respond", "arguments": {}}\n</tool_call>',
    '<tool_call>\n{"name": "respond", "arguments": {}}\n</tool_call>',
])
def test_regex_rejects_the_three_failures(text):
    assert re.fullmatch(FORMAT_REGEX, text) is None


def test_gbnf_has_the_same_structure():
    assert FORMAT_GBNF.startswith("root ::= ")
    for piece in ('"<thinking>"', '"</thinking>"', '"<tool_call>"', '"</tool_call>"', "[^<]"):
        assert piece in FORMAT_GBNF


@pytest.mark.slow
def test_banned_texts_are_single_qwen_tokens():
    from paceron_common.tokens import _tokenizer

    assert [_tokenizer().encode(t, add_special_tokens=False).ids for t in BANNED_TEXTS] == [[64415]]
