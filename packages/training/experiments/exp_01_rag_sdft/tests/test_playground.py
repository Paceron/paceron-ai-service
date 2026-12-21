import json

import pytest
import yaml
from fastapi.testclient import TestClient

from rag_sdft_01 import playground as pg
from rag_sdft_01.config import EXPERIMENT_DIR, load_config
from rag_sdft_01.monitor_api import create_app
from rag_sdft_01.progress import Progress

TOKEN = "token-de-prueba"
H = {"Authorization": f"Bearer {TOKEN}"}
SYSTEM = "You are the in-app help assistant of Paceron."
USER = ("<context>\nuser: Ana Demo\nroles: runner\ndate: 2027-01-01 10:00 (America/Argentina/Cordoba)\n</context>\n"
        "<query>\n¿Cómo creo un equipo?\n</query>")


class FakeBackend:
    """Cuenta cuántos backbones y adapters se cargan: tiene que haber uno solo de cada uno."""
    loads = 0
    closes = 0

    def __init__(self):
        self.adapters_added: list[str] = []

    def load(self, cfg):
        FakeBackend.loads += 1

    def add_adapter(self, name, path):
        self.adapters_added.append(name)

    def generate(self, messages, adapter, *, max_new_tokens, temperature, top_p, seed, top_k,
                 repetition_penalty=None, sample_top_k=None, guardrails=False):
        text = '<thinking>\nbusco\n</thinking>\n<tool_call>\n{"name": "search_docs", "arguments": {"query": "equipo"}}\n</tool_call>'
        top = [{"id": i, "text": f"t{i}", "logprob": -float(i)} for i in range(top_k)]
        return {"text": text, "tokens": [{"id": 0, "text": "<", "logprob": 0.0, "rank": 1, "top": top}],
                "prompt_tokens": sum(len(m["content"]) for m in messages), "finish": "eos",
                "adapter_used": adapter, "system_seen": messages[0]["content"], "rep_seen": repetition_penalty,
                "guardrails_seen": guardrails}

    def close(self):
        FakeBackend.closes += 1


@pytest.fixture
def env(tmp_path):
    FakeBackend.loads = FakeBackend.closes = 0
    data = yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))
    data["output_dir"] = str(tmp_path / "out")
    data["max_new_tokens"], data["max_model_len"] = 512, 8192
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    d = tmp_path / "out" / "data"
    d.mkdir(parents=True)
    ex = {"id": "eval:equipos-crear:1", "source": "eval", "prompt": "rag@9",
          "prefix": [{"role": "system", "content": "viejo"}, {"role": "user", "content": USER},
                     {"role": "assistant", "content": "<thinking>a</thinking>"}, {"role": "tool", "content": "<area>"}],
          "demo": {"role": "assistant", "content": "demo de deepseek"}}
    (d / "eval.jsonl").write_text(json.dumps(ex) + "\n", encoding="utf-8")
    (d / "train.jsonl").write_text(json.dumps({**ex, "id": "eval:otro:0"}) + "\n", encoding="utf-8")
    (d / "sandbox_cases.jsonl").write_text(json.dumps({
        "id": "refusals:clima", "kind": "refusals", "user": "Ana Demo", "roles": ["runner"],
        "date": "2027-01-01 10:00 (America/Argentina/Cordoba)", "target_section": None,
        "turns": [{"text": "¿Va a llover?", "expect": "refused"}]}) + "\n", encoding="utf-8")
    adapter = tmp_path / "out" / "runs" / "corrida" / "adapter"
    adapter.mkdir(parents=True)
    (adapter.parent / "config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": data["model_name"]}),
                                                 encoding="utf-8")
    launched = []
    engine = pg.Engine(load_config(cfg_path), backend_factory=FakeBackend)
    client = TestClient(create_app(TOKEN, cfg_path, launcher=lambda cmd, log: launched.append(cmd) or 1, engine=engine))
    return client, engine, tmp_path


def load(client, engine):
    assert client.post("/api/playground/load", headers=H).status_code == 200
    engine._thread.join()
    assert client.get("/api/playground/status", headers=H).json()["state"] == "listo"


def test_items_list_exercises_and_sandbox_cases_with_todays_system(env, monkeypatch):
    monkeypatch.setattr("rag_sdft_01.run.current_system", lambda cfg: SYSTEM)
    client, _, _ = env
    assert client.get("/api/playground/items").status_code == 401
    items = {x["id"]: x for x in client.get("/api/playground/items", headers=H).json()}
    assert items["eval:equipos-crear:1"] == {
        "id": "eval:equipos-crear:1", "split": "eval", "source": "eval", "question": "¿Cómo creo un equipo?",
        "turn": 1, "expect": None, "n_messages": 4, "has_demo": True}
    assert items["eval:otro:0"]["split"] == "train"
    assert items["sandbox:refusals:clima"]["expect"] == "refused"
    full = client.get("/api/playground/items/eval:equipos-crear:1", headers=H).json()
    assert full["messages"][0]["content"] == SYSTEM and full["demo"] == "demo de deepseek"
    case = client.get("/api/playground/items/sandbox:refusals:clima", headers=H).json()
    assert [m["role"] for m in case["messages"]] == ["system", "user"]
    assert "<query>\n¿Va a llover?\n</query>" in case["messages"][1]["content"]
    assert client.get("/api/playground/items/nada", headers=H).status_code == 404


def test_generate_needs_the_model_loaded_and_returns_top_k(env):
    client, engine, _ = env
    body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "hola"}], "top_k": 10}
    assert client.post("/api/playground/generate", headers=H, json=body).status_code == 409
    load(client, engine)
    r = client.post("/api/playground/generate", headers=H, json=body).json()
    assert len(r["tokens"][0]["top"]) == 10
    assert r["parse"] == {"ok": True, "tool": "search_docs", "arguments": {"query": "equipo"}}
    assert r["max_new_tokens"] == 512 and r["adapter_used"] is None and r["system_seen"] == "s"
    assert r["rep_seen"] is None  # None = la del modelo
    body["repetition_penalty"] = 1.0
    assert client.post("/api/playground/generate", headers=H, json=body).json()["rep_seen"] == 1.0


def test_one_backbone_and_each_adapter_loaded_once(env):
    client, engine, _ = env
    load(client, engine)
    client.post("/api/playground/load", headers=H)  # cargar de nuevo no duplica
    msgs = [{"role": "user", "content": "hola"}]
    for adapter in ("corrida/adapter", "corrida/adapter", None, "corrida/adapter"):
        r = client.post("/api/playground/generate", headers=H, json={"messages": msgs, "adapter": adapter})
        assert r.status_code == 200
    assert FakeBackend.loads == 1
    assert engine.backend.adapters_added == ["corrida_adapter"]
    status = client.get("/api/playground/status", headers=H).json()
    assert status["adapters"] == [{"name": "corrida/adapter", "run": "corrida", "checkpoint": "adapter"}]
    assert status["adapters_loaded"] == ["corrida/adapter"]


def test_launching_a_training_frees_the_playground_model(env):
    client, engine, _ = env
    load(client, engine)
    r = client.post("/api/runs", headers=H, json={"run_name": "nueva", "overrides": {"steps": 4}})
    assert r.json()["playground_freed"] is True
    assert FakeBackend.closes == 1 and engine.state == "vacío"


def test_does_not_load_a_second_backbone_while_training(env):
    client, engine, tmp_path = env
    run = tmp_path / "out" / "runs" / "entrenando"
    run.mkdir()
    (run / "config.json").write_text("{}", encoding="utf-8")
    Progress(run, steps=4, eval_every=0, eval_at_start=False, echo=False).step_done(1, 1.0)
    r = client.post("/api/playground/load", headers=H)
    assert r.status_code == 409 and "entrenando" in r.json()["detail"]
    assert FakeBackend.loads == 0
    assert client.get("/api/playground/status", headers=H).json()["trainings"] == ["entrenando"]


def _training(tmp_path):
    run = tmp_path / "out" / "runs" / "entrenando"
    run.mkdir()
    (run / "config.json").write_text("{}", encoding="utf-8")
    Progress(run, steps=4, eval_every=0, eval_at_start=False, echo=False).step_done(1, 1.0)


def test_second_copy_during_training_only_if_asked_and_it_fits(env, monkeypatch):
    client, engine, tmp_path = env
    _training(tmp_path)
    gpu = {"name": "A5000", "util": 30, "mem_used_mb": 17500, "mem_total_mb": 24564}
    monkeypatch.setattr("rag_sdft_01.monitor_api.gpu_status", lambda: [gpu])
    need = client.get("/api/playground/status", headers=H).json()["vram_needed_mb"]
    assert 5000 <= need <= 8000  # Qwen 7B en 4 bits
    gpu["mem_used_mb"] = 24564 - need + 100  # no entra
    r = client.post("/api/playground/load", headers=H, json={"force": True})
    assert r.status_code == 409 and "VRAM" in r.json()["detail"] and FakeBackend.loads == 0
    gpu["mem_used_mb"] = 17500
    r = client.post("/api/playground/load", headers=H, json={"force": True})
    assert r.status_code == 200
    engine._thread.join()
    assert FakeBackend.loads == 1 and engine.state == "listo"


def test_without_gpu_info_force_still_loads(env, monkeypatch):
    client, engine, tmp_path = env
    _training(tmp_path)
    monkeypatch.setattr("rag_sdft_01.monitor_api.gpu_status", lambda: None)  # CPU o sin nvidia-smi
    assert client.post("/api/playground/load", headers=H, json={"force": True}).status_code == 200
    engine._thread.join()
    assert FakeBackend.loads == 1


@pytest.mark.parametrize("body", [
    {"messages": []},
    {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [{"role": "user", "content": "x"}], "top_k": 50},
    {"messages": [{"role": "user", "content": "x"}], "repetition_penalty": 5},
    {"messages": [{"role": "user", "content": "x"}], "adapter": "../afuera/adapter"},
    {"messages": [{"role": "user", "content": "x"}], "adapter": "corrida/config.json"},
])
def test_generate_rejects_bad_requests(env, body):
    client, engine, _ = env
    load(client, engine)
    assert client.post("/api/playground/generate", headers=H, json=body).status_code == 400


def test_unload_frees_the_backbone(env):
    client, engine, _ = env
    load(client, engine)
    assert client.post("/api/playground/unload", headers=H).json()["freed"] is True
    assert FakeBackend.closes == 1 and engine.backend is None


def test_parse_check_reports_the_agent_error():
    assert pg.parse_check("<thinking>x</thinking>")["ok"] is False
    assert "tool_call" in pg.parse_check("<thinking>x</thinking>")["error"]


def test_guardrails_are_off_unless_asked(env):
    client, engine, _ = env
    load(client, engine)
    body = {"messages": [{"role": "user", "content": "hola"}]}
    assert client.post("/api/playground/generate", headers=H, json=body).json()["guardrails_seen"] is False
    body["guardrails"] = True
    r = client.post("/api/playground/generate", headers=H, json=body).json()
    assert r["guardrails_seen"] is True and r["guardrails"] is True
