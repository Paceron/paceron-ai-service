import json

import httpx
import pytest

from paceron_common.settings import Settings, SettingsError
from paceron_engine.router import Router


class Spy:
    """Router con transporte falso que guarda cada pedido."""

    def __init__(self, env: dict):
        self.seen: list[httpx.Request] = []

        def handler(req: httpx.Request) -> httpx.Response:
            self.seen.append(req)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})

        settings = Settings.from_env({"AI_SERVICE_TOKEN": "t", **env})
        self.router = Router(settings, transport=httpx.MockTransport(handler))

    def call(self, harness: str) -> tuple[str, dict]:
        self.router.client_for(harness).complete([{"role": "user", "content": "hola"}], max_tokens=5, temperature=0)
        return str(self.seen[-1].url), json.loads(self.seen[-1].content)


def test_override_per_harness_wins():
    r = Spy(
        {"PACERON_ENGINE": "vllm", "PACERON_MODEL_RAG": "openrouter:deepseek/x", "OPENROUTER_API_KEY": "k"}
    )
    url, body = r.call("rag")
    assert url.startswith("https://openrouter.ai/api/v1")
    assert body["model"] == "deepseek/x"
    url, body = r.call("sql")
    assert url.startswith("http://127.0.0.1:8099/v1")


def test_vllm_uses_adapter_if_present():
    r = Spy({"PACERON_ENGINE": "vllm", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("rag")
    assert body["model"] == "rag"


def test_vllm_without_adapter_uses_base():
    r = Spy({"PACERON_ENGINE": "vllm", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("sql")
    assert body["model"] == "base"


def test_llamacpp_lora_index():
    r = Spy({"PACERON_ENGINE": "llamacpp", "PACERON_ADAPTERS": "rag,sql"})
    _, body = r.call("sql")
    assert body["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
    _, body = r.call("plans")
    assert all(l["scale"] == 0.0 for l in body["lora"])


def test_openrouter_by_default():
    r = Spy({"OPENROUTER_API_KEY": "k", "PACERON_OPENROUTER_MODEL": "deepseek/y"})
    url, body = r.call("rag")
    assert url.startswith("https://openrouter.ai/api/v1")
    assert body["model"] == "deepseek/y"


def test_teacher_client_uses_slug():
    r = Spy({"PACERON_ENGINE": "vllm", "OPENROUTER_API_KEY": "k"})
    r.router.teacher_client("deepseek/z").complete([{"role": "user", "content": "x"}], max_tokens=5, temperature=0)
    assert json.loads(r.seen[-1].content)["model"] == "deepseek/z"


def test_openrouter_without_key_fails_clearly():
    r = Spy({})
    with pytest.raises(SettingsError, match="OPENROUTER_API_KEY"):
        r.router.client_for("rag")


@pytest.mark.parametrize(
    "env",
    [{"PACERON_ENGINE": "ollama"}, {"PACERON_ENGINE": "vllm", "PACERON_MODEL_RAG": "groq:x"}],
)
def test_unknown_engine_fails(env):
    with pytest.raises(SettingsError):
        Spy(env).router.client_for("rag")


def test_local_engines_turn_off_the_models_sampling_defaults():
    # vLLM toma repetition_penalty y top_k del generation_config de Qwen si no se mandan; llama.cpp usa los
    # suyos. Se mandan explícitos para que el agente genere como el sandbox del entrenamiento.
    r = Spy({"PACERON_ENGINE": "vllm", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("rag")
    assert body["repetition_penalty"] == 1.0 and body["top_k"] == 0
    r = Spy({"PACERON_ENGINE": "llamacpp", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("rag")
    assert body["repeat_penalty"] == 1.0 and body["top_k"] == 0


def test_local_engines_send_the_guardrails_by_default():
    from paceron_common.guardrails import BANNED_TEXTS, FORMAT_GBNF

    r = Spy({"PACERON_ENGINE": "vllm", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("rag")
    assert body["structured_outputs"] == {"grammar": FORMAT_GBNF}
    assert body["bad_words"] == list(BANNED_TEXTS)
    r = Spy({"PACERON_ENGINE": "llamacpp", "PACERON_ADAPTERS": "rag"})
    _, body = r.call("rag")
    assert body["grammar"] == FORMAT_GBNF
    assert body["logit_bias"] == [[t, False] for t in BANNED_TEXTS]


def test_guardrails_can_be_turned_off_to_see_the_raw_model():
    for engine in ("vllm", "llamacpp"):
        r = Spy({"PACERON_ENGINE": engine, "PACERON_ADAPTERS": "rag", "PACERON_GUARDRAILS": "0"})
        _, body = r.call("rag")
        assert not {"structured_outputs", "bad_words", "grammar", "logit_bias"} & set(body)


def test_openrouter_never_gets_guardrails():
    r = Spy({"PACERON_ENGINE": "openrouter", "OPENROUTER_API_KEY": "k"})
    _, body = r.call("rag")
    assert not {"structured_outputs", "bad_words", "grammar", "logit_bias"} & set(body)
