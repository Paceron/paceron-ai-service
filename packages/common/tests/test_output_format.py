import pytest

from paceron_common.output_format import (
    FormatError,
    ModelResponse,
    ToolCall,
    parse_response,
    render_response,
)

VALID = (
    "<thinking>Busco.</thinking>\n"
    "<tool_call>\n"
    '{"name": "search_docs", "arguments": {"query": "cuota"}}\n'
    "</tool_call>"
)


def test_parses_valid():
    r = parse_response(VALID)
    assert r.thinking == "Busco."
    assert r.call.name == "search_docs"
    assert r.call.arguments == {"query": "cuota"}


def test_round_trip():
    assert render_response(parse_response(VALID)) == VALID


def test_render_builds_expected_text():
    r = ModelResponse(thinking="Busco.", call=ToolCall("search_docs", {"query": "cuota"}))
    assert render_response(r) == VALID


def test_unicode():
    text = (
        "<thinking>El corredor pregunta por la señal GPS.</thinking>\n"
        "<tool_call>\n"
        '{"name": "respond", "arguments": {"text": "Andá a Configuración → Ubicación."}}\n'
        "</tool_call>"
    )
    r = parse_response(text)
    assert r.call.arguments["text"] == "Andá a Configuración → Ubicación."
    assert render_response(r) == text


def test_tolerates_surrounding_whitespace():
    r = parse_response("\n  " + VALID + "\n\n")
    assert r.call.name == "search_docs"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            '<tool_call>\n{"name": "respond", "arguments": {"text": "hola"}}\n</tool_call>',
            id="missing_thinking",
        ),
        pytest.param(
            VALID + '\n<tool_call>\n{"name": "respond", "arguments": {"text": "x"}}\n</tool_call>',
            id="two_tool_calls",
        ),
        pytest.param(
            '<thinking>Busco.</thinking>\n<tool_call>\n{"name": "search_docs", "arguments": {"query": }\n</tool_call>',
            id="invalid_json",
        ),
        pytest.param("Claro, te explico.\n" + VALID, id="text_outside_tags"),
        pytest.param(
            '<thinking>Busco.</thinking>\n<tool_call>\n{"arguments": {"query": "cuota"}}\n</tool_call>',
            id="missing_name",
        ),
        pytest.param(
            '<thinking>Busco.</thinking>\n<tool_call>\n{"name": "search_docs", "arguments": "cuota"}\n</tool_call>',
            id="arguments_not_object",
        ),
        pytest.param(
            '<thinking>  </thinking>\n<tool_call>\n{"name": "search_docs", "arguments": {"query": "cuota"}}\n</tool_call>',
            id="empty_thinking",
        ),
    ],
)
def test_format_errors(text):
    with pytest.raises(FormatError) as exc:
        parse_response(text)
    assert exc.value.reason
    # El motivo vuelve al modelo dentro de <format_error>: todo lo que ve el modelo va en inglés.
    assert exc.value.reason.isascii(), exc.value.reason


@pytest.mark.parametrize("tool", ["refuse", "respond", "search_docs"])
def test_tool_name_used_as_tag(tool):
    text = f'<thinking>No.</thinking>\n<{tool}>\n{{"message": "x", "close_chat": false}}\n</{tool}>'
    with pytest.raises(FormatError) as exc:
        parse_response(text)
    assert f"<{tool}>" in exc.value.reason and "<tool_call>" in exc.value.reason
