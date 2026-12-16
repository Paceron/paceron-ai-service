import json

import httpx
import pytest

from paceron_engine.clients import (
    EngineError,
    OpenAICompatClient,
    llamacpp_client,
    openrouter_client,
)

MSGS = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "¿Cómo pago?"},
    {"role": "assistant", "content": "<thinking>x</thinking>"},
    {"role": "tool", "content": "resultado"},
]


def ok_body(text="hola", cost=None):
    usage = {"prompt_tokens": 10, "completion_tokens": 3}
    if cost is not None:
        usage["cost"] = cost
    return {"model": "m", "choices": [{"message": {"role": "assistant", "content": text}}], "usage": usage}


class Recorder:
    def __init__(self, status=200, body=None, exc=None):
        self.status, self.body, self.exc = status, body if body is not None else ok_body(), exc
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.exc:
            raise self.exc
        return httpx.Response(self.status, json=self.body)

    def sent(self) -> dict:
        return json.loads(self.requests[-1].content)


def complete(client):
    return client.complete(MSGS, max_tokens=50, temperature=0.0)


def test_sends_messages_and_parses():
    rec = Recorder()
    c = OpenAICompatClient("http://x/v1", "rag", transport=httpx.MockTransport(rec))
    out = complete(c)
    assert str(rec.requests[0].url) == "http://x/v1/chat/completions"
    body = rec.sent()
    assert body["model"] == "rag"
    assert body["max_tokens"] == 50 and body["temperature"] == 0.0 and body["top_p"] == 1.0
    assert out.text == "hola" and out.tokens_in == 10 and out.tokens_out == 3
    assert out.cost_usd is None


def test_openrouter_sends_deny_and_no_reasoning():
    rec = Recorder()
    c = openrouter_client("k", "deepseek/x", transport=httpx.MockTransport(rec))
    complete(c)
    body = rec.sent()
    assert str(rec.requests[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert rec.requests[0].headers["authorization"] == "Bearer k"
    assert body["provider"] == {"data_collection": "deny"}
    assert body["reasoning"] == {"effort": "none"}


def test_tool_becomes_user():
    rec = Recorder()
    complete(openrouter_client("k", "m", transport=httpx.MockTransport(rec)))
    assert rec.sent()["messages"][3] == {
        "role": "user",
        "content": "<tool_response>\nresultado\n</tool_response>",
    }


def test_llamacpp_enables_only_its_lora():
    rec = Recorder()
    complete(llamacpp_client("http://127.0.0.1:8099/v1", 1, 3, transport=httpx.MockTransport(rec)))
    assert rec.sent()["lora"] == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 1.0},
        {"id": 2, "scale": 0.0},
    ]


def test_llamacpp_base_disables_all():
    rec = Recorder()
    complete(llamacpp_client("http://h/v1", None, 2, transport=httpx.MockTransport(rec)))
    assert all(l["scale"] == 0.0 for l in rec.sent()["lora"])


def test_timeout_gives_engine_error_timeout():
    rec = Recorder(exc=httpx.ReadTimeout("lento"))
    with pytest.raises(EngineError) as e:
        complete(OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(rec)))
    assert e.value.timeout is True


@pytest.mark.parametrize("status", [500, 502, 503, 429, 401, 402])
def test_5xx_gives_engine_unavailable(status):
    rec = Recorder(status=status, body={"error": {"message": "no"}})
    with pytest.raises(EngineError) as e:
        complete(OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(rec)))
    assert e.value.available is False and e.value.timeout is False


def test_connection_refused_is_unavailable():
    rec = Recorder(exc=httpx.ConnectError("caído"))
    with pytest.raises(EngineError) as e:
        complete(OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(rec)))
    assert e.value.available is False


def test_400_is_request_error():
    rec = Recorder(status=400, body={"error": {"message": "mal"}})
    with pytest.raises(EngineError) as e:
        complete(OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(rec)))
    assert e.value.available is True


def test_200_without_choices_is_error():
    rec = Recorder(body={"error": {"message": "upstream"}})
    with pytest.raises(EngineError):
        complete(OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(rec)))


def test_cost_from_usage():
    rec = Recorder(body=ok_body(cost=0.00042))
    out = complete(openrouter_client("k", "m", transport=httpx.MockTransport(rec)))
    assert out.cost_usd == pytest.approx(0.00042)


def test_healthy_uses_root_health():
    seen = []

    def handler(req):
        seen.append(str(req.url))
        return httpx.Response(200, json={"status": "ok"})

    c = OpenAICompatClient("http://127.0.0.1:8099/v1", "m", transport=httpx.MockTransport(handler))
    assert c.healthy() is True
    assert seen == ["http://127.0.0.1:8099/health"]


def test_healthy_false_when_down():
    def handler(req):
        raise httpx.ConnectError("no")

    c = OpenAICompatClient("http://h/v1", "m", transport=httpx.MockTransport(handler))
    assert c.healthy() is False


def test_openrouter_always_healthy():
    def handler(req):
        raise AssertionError("no debería llamar")

    assert openrouter_client("k", "m", transport=httpx.MockTransport(handler)).healthy() is True
