import pytest


from paceron_common.output_format import FormatError
from paceron_engine.clients import EngineError
from paceron_harness.agent import Agent, history_for_model, strip_thinking
from paceron_harness.testing import ScriptedClient, call


def words(messages) -> int:
    return sum(len(m["content"].split()) + 1 for m in messages)


class Search:
    name, final = "search_docs", False

    def __init__(self):
        self.queries = []

    def validate(self, a):
        if not isinstance(a.get("query"), str) or not a["query"].strip():
            raise FormatError('search_docs needs "query"')

    def run(self, a):
        self.queries.append(a["query"])
        return f"resultado de {a['query']}"


class Respond:
    name, final = "respond", True

    def validate(self, a):
        if not isinstance(a.get("text"), str) or not a["text"].strip():
            raise FormatError('respond needs "text"')


class Refuse:
    name, final = "refuse", True

    def validate(self, a):
        if not isinstance(a.get("message"), str) or not isinstance(a.get("close_chat"), bool):
            raise FormatError('refuse needs "message" and boolean "close_chat"')


def agent(responses, **kw):
    client = ScriptedClient(responses)
    search = Search()
    kw.setdefault("count", words)
    return Agent(client, [search, Respond(), Refuse()], **kw), client, search


def test_search_then_respond():
    a, client, search = agent([call("search_docs", query="cuota"), call("respond", text="Tocá Pagar.")])
    r = a.turn("sys", [], "hola")
    assert r.error is None and r.final.name == "respond"
    assert [m["role"] for m in r.messages] == ["assistant", "tool", "assistant"]
    assert r.messages[1]["content"] == "resultado de cuota"
    assert search.queries == ["cuota"]
    assert len(client.calls) == 2
    assert client.calls[0] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hola"}]


def test_direct_response():
    a, client, _ = agent([call("respond", text="Hola.")])
    r = a.turn("sys", [], "hola")
    assert r.final.arguments == {"text": "Hola."} and len(r.messages) == 1


def test_invalid_format_retries_and_recovers():
    a, client, _ = agent(["texto suelto", call("respond", text="Ok.")])
    r = a.turn("sys", [], "hola")
    assert r.error is None and r.final.name == "respond"
    assert [m["role"] for m in r.messages] == ["assistant"]
    retry_msg = client.calls[1][-1]
    assert retry_msg["role"] == "user" and retry_msg["content"].startswith("<format_error>")
    assert client.calls[1][-2] == {"role": "assistant", "content": "texto suelto"}


def test_invalid_format_twice_is_error():
    a, _, _ = agent(["mal", "mal otra vez"])
    r = a.turn("sys", [], "hola")
    assert r.error == "format" and r.final is None


def test_no_retry_errors_directly():
    a, client, _ = agent(["mal"], retry_format=False)
    assert a.turn("sys", [], "hola").error == "format"
    assert len(client.calls) == 1


def test_unknown_tool_is_format_error():
    a, client, _ = agent([call("delete_everything"), call("respond", text="Ok.")])
    r = a.turn("sys", [], "hola")
    assert r.error is None
    assert "delete_everything" in client.calls[1][-1]["content"]


def test_close_chat_string_is_format_error():
    a, _, _ = agent([call("refuse", message="No.", close_chat="true")], retry_format=False)
    assert a.turn("sys", [], "hola").error == "format"


def test_respond_without_text_is_format_error():
    a, _, _ = agent([call("respond"), call("respond", text="")])
    assert a.turn("sys", [], "hola").error == "format"


def test_fourth_intermediate_not_run():
    responses = [call("search_docs", query=f"q{i}") for i in range(4)] + [call("respond", text="Listo.")]
    a, client, search = agent(responses)
    r = a.turn("sys", [], "hola")
    assert r.error is None and r.final.name == "respond"
    assert search.queries == ["q0", "q1", "q2"]
    assert client.calls[4][-1] == {
        "role": "tool",
        "content": "Limit of 3 tools reached. Respond with what you have or refuse.",
    }


def test_tool_limit_twice_is_error():
    a, _, search = agent([call("search_docs", query=f"q{i}") for i in range(5)])
    r = a.turn("sys", [], "hola")
    assert r.error == "tool_limit"
    assert len(search.queries) == 3


def test_engine_error_propagates():
    a, _, _ = agent([EngineError("caído", available=False)])
    with pytest.raises(EngineError):
        a.turn("sys", [], "hola")


def test_strip_thinking():
    assert strip_thinking(call("respond", thinking="Largo razonamiento.", text="x")).startswith("<tool_call>")


def turn_messages(i: int) -> list[dict]:
    return [
        {"role": "user", "content": f"pregunta {i}"},
        {"role": "assistant", "content": call("search_docs", thinking="uno dos tres cuatro", query="q")},
        {"role": "tool", "content": "resultado " * 5},
        {"role": "assistant", "content": call("respond", thinking="cinco seis", text=f"respuesta {i}")},
    ]


def test_history_keeps_thinking_when_it_fits():
    # Si el historial no tiene <thinking>, el modelo lo imita y deja de escribirlo (visto con DeepSeek).
    history = turn_messages(0)
    assert history_for_model(history, budget=10_000, count=words) == history


def test_history_strips_thinking_only_when_over_budget():
    history = [m for i in range(3) for m in turn_messages(i)]
    full = words(history)
    stripped = words([{**m, "content": strip_thinking(m["content"])} for m in history])
    out = history_for_model(history, budget=stripped, count=words)
    assert stripped < full
    assert len(out) == len(history)
    assert all("<thinking>" not in m["content"] for m in out)
    assert out[0] == {"role": "user", "content": "pregunta 0"}


def test_retry_is_per_call():
    responses = ["sin formato", call("search_docs", query="q"), "otra vez mal", call("respond", text="Listo.")]
    a, client, search = agent(responses)
    r = a.turn("sys", [], "hola")
    assert r.error is None and r.final.name == "respond"
    assert [m["role"] for m in r.messages] == ["assistant", "tool", "assistant"]
    assert len(client.calls) == 4


def test_long_history_drops_old_turns():
    history = [m for i in range(40) for m in turn_messages(i)]
    out = history_for_model(history, budget=60, count=words)
    assert words(out) <= 60
    assert out[0]["role"] == "user"
    assert out[-1]["content"].endswith("respuesta 39\"}}\n</tool_call>")
    assert history[0]["content"] == "pregunta 0"  # no muta la entrada

    a, client, _ = agent([call("respond", text="Ok.")], prompt_budget=80)
    r = a.turn("sys", history, "pregunta nueva")
    assert r.error is None
    assert client.calls[0][-1] == {"role": "user", "content": "pregunta nueva"}
    assert words(client.calls[0]) <= 80


def test_current_turn_too_long_is_error():
    a, client, _ = agent([], prompt_budget=10)
    r = a.turn("sys", [], " ".join(["palabra"] * 50))
    assert r.error == "context_too_long"
    assert client.calls == []
