import copy

from paceron_common.messages import to_provider, wrap_tool_result

CONV = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "hola"},
    {"role": "assistant", "content": "<thinking>a</thinking>\n<tool_call>\n{}\n</tool_call>"},
    {"role": "tool", "content": "resultado"},
]


def test_wrap_tool_result():
    assert wrap_tool_result("x") == "<tool_response>\nx\n</tool_response>"


def test_tool_becomes_wrapped_user():
    out = to_provider(CONV, supports_tool_role=False)
    assert out[3] == {"role": "user", "content": "<tool_response>\nresultado\n</tool_response>"}
    assert out[:3] == CONV[:3]


def test_tool_kept_when_supported():
    assert to_provider(CONV, supports_tool_role=True) == CONV


def test_input_not_mutated():
    before = copy.deepcopy(CONV)
    out = to_provider(CONV, supports_tool_role=False)
    out[0]["content"] = "cambiado"
    assert CONV == before
