import asyncio
import threading
from dataclasses import replace
from datetime import UTC, datetime

import httpx
import pytest

from paceron_common.settings import Settings
from paceron_engine.clients import EngineError
from paceron_harness.api import create_app
from paceron_harness.context import User
from paceron_harness.rag.agent import RagResult
from paceron_harness.store import SessionStore

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
USER = {"user": {"name": "Juan Pérez", "roles": ["runner"]}}


def settings(**env) -> Settings:
    return Settings.from_env({"AI_SERVICE_TOKEN": TOKEN, **{k: str(v) for k, v in env.items()}})


A1 = "<thinking>busco el tema</thinking><tool_call>{}</tool_call>"
A2 = "<thinking> ya lo tengo </thinking><tool_call>{}</tool_call>"


def echo_agent(user, history, text, now):
    """Agente falso: contesta con el texto y deja un historial creíble."""
    if text == "cerrá":
        return RagResult("closed", "Chau.", [{"role": "user", "content": text}, {"role": "assistant", "content": "x"}])
    return RagResult(
        "answered",
        f"eco: {text}",
        [
            {"role": "user", "content": f"<query>{text}</query>"},
            {"role": "assistant", "content": A1},
            {"role": "tool", "content": "t1"},
            {"role": "assistant", "content": A2},
        ],
    )


class Blocking:
    """Agente falso que se queda esperando hasta que el test lo libere."""

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()

    def __call__(self, user, history, text, now):
        self.started.set()
        self.release.wait(10)
        return echo_agent(user, history, text, now)


def client_for(tmp_path, agent=echo_agent, searcher=None, timeout_s=None, **env):
    s = settings(**env)
    app = create_app(
        replace(s, timeout_s=timeout_s) if timeout_s else s,
        {"rag": agent},
        SessionStore(tmp_path / "s.db"),
        searcher=searcher,
        clock=lambda: datetime(2026, 12, 16, 13, 0, tzinfo=UTC),
        info={"engine": "openrouter", "adapters": [], "corpus_hash": "abc", "embedder": "fake"},
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH)


async def new_session(c) -> str:
    r = await c.post("/v1/rag/sessions", json=USER)
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "open"
    return r.json()["id"]


async def test_no_token_401(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.post("/v1/rag/sessions", json=USER, headers={"Authorization": ""})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


async def test_wrong_token_401(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.get("/v1/rag/sessions/x", headers={"Authorization": "Bearer otro"})
    assert r.status_code == 401


async def test_no_docs(tmp_path):
    async with client_for(tmp_path) as c:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert (await c.get(path)).status_code == 404


async def test_creates_session_and_replies(tmp_path):
    async with client_for(tmp_path) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
    assert r.status_code == 200
    assert r.json() == {"status": "answered", "text": "eco: hola", "thinking": ["busco el tema", "ya lo tengo"]}


async def test_history_only_visible(tmp_path):
    async with client_for(tmp_path) as c:
        sid = await new_session(c)
        await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        r = await c.get(f"/v1/rag/sessions/{sid}")
    body = r.json()
    assert body["id"] == sid and body["status"] == "open"
    assert [(m["role"], m["text"]) for m in body["messages"]] == [("user", "hola"), ("assistant", "eco: hola")]


async def test_history_keeps_the_thinking_of_each_answer(tmp_path):
    # Al reabrir una conversación, cada respuesta trae el razonamiento de su turno (y solo el de su turno).
    async with client_for(tmp_path) as c:
        sid = await new_session(c)
        await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "chau"})
        msgs = (await c.get(f"/v1/rag/sessions/{sid}")).json()["messages"]
    assert [m.get("thinking") for m in msgs] == [None, ["busco el tema", "ya lo tengo"], None, ["busco el tema", "ya lo tengo"]]


async def test_closed_closes_and_rejects_next_409(tmp_path):
    async with client_for(tmp_path) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "cerrá"})
        assert r.json() == {"status": "closed", "text": "Chau.", "thinking": []}
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        assert r.status_code == 409 and r.json()["error"]["code"] == "session_closed"
        assert (await c.get(f"/v1/rag/sessions/{sid}")).json()["status"] == "closed"


async def test_unknown_harness_404(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.post("/v1/nope/sessions", json=USER)
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_harness"


async def test_session_of_other_harness_404(tmp_path):
    app_store = SessionStore(tmp_path / "s.db")
    sid = app_store.create_session("sql", User("A", ("trainer",)))
    async with client_for(tmp_path) as c:
        r = await c.get(f"/v1/rag/sessions/{sid}")
        assert r.status_code == 404 and r.json()["error"]["code"] == "session_not_found"
        r = await c.get("/v1/rag/sessions/inexistente")
        assert r.status_code == 404


async def test_long_text_400_with_field(tmp_path):
    async with client_for(tmp_path) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "a" * 1001})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "validation_error"
    assert r.json()["error"]["field"] == "text"


@pytest.mark.parametrize(
    "roles", [[], ["admin"], ["runner", "runner"], ["runner", "trainer", "runner"], ["corredor"]]
)
async def test_invalid_roles_400(tmp_path, roles):
    async with client_for(tmp_path) as c:
        r = await c.post("/v1/rag/sessions", json={"user": {"name": "Ana", "roles": roles}})
    assert r.status_code == 400
    assert r.json()["error"]["field"].startswith("user.roles")


async def test_concurrent_double_message_409(tmp_path):
    agent = Blocking()
    async with client_for(tmp_path, agent) as c:
        sid = await new_session(c)
        first = asyncio.create_task(c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "uno"}))
        await asyncio.to_thread(agent.started.wait, 5)
        second = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "dos"})
        agent.release.set()
        first = await first
    assert second.status_code == 409 and second.json()["error"]["code"] == "turn_in_progress"
    assert first.status_code == 200 and first.json()["text"] == "eco: uno"


async def test_engine_down_503_and_session_usable(tmp_path):
    calls = {"n": 0}

    def flaky(user, history, text, now):
        calls["n"] += 1
        if calls["n"] == 1:
            raise EngineError("caído", available=False)
        return echo_agent(user, history, text, now)

    async with client_for(tmp_path, flaky) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        assert r.status_code == 503 and r.json()["error"]["code"] == "engine_unavailable"
        assert (await c.get(f"/v1/rag/sessions/{sid}")).json()["messages"] == []
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        assert r.status_code == 200


async def test_engine_timeout_error_is_504(tmp_path):
    def slow(user, history, text, now):
        raise EngineError("lento", timeout=True)

    async with client_for(tmp_path, slow) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
    assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"


async def test_timeout_504(tmp_path):
    agent = Blocking()
    async with client_for(tmp_path, agent, timeout_s=1) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        agent.release.set()
        assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
        assert (await c.get(f"/v1/rag/sessions/{sid}")).json()["messages"] == []


async def test_model_error_502_not_persisted(tmp_path):
    def broken(user, history, text, now):
        return RagResult("error", "", [{"role": "user", "content": text}], "format")

    async with client_for(tmp_path, broken) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        assert r.status_code == 502 and r.json()["error"]["code"] == "model_error"
        assert (await c.get(f"/v1/rag/sessions/{sid}")).json()["messages"] == []


async def test_queue_full_429_retry_after(tmp_path):
    agent = Blocking()
    async with client_for(tmp_path, agent, PACERON_PARALLEL=1, PACERON_MAX_QUEUE=0) as c:
        a, b = await new_session(c), await new_session(c)
        first = asyncio.create_task(c.post(f"/v1/rag/sessions/{a}/messages", json={"text": "uno"}))
        await asyncio.to_thread(agent.started.wait, 5)
        r = await c.post(f"/v1/rag/sessions/{b}/messages", json={"text": "dos"})
        agent.release.set()
        await first
    assert r.status_code == 429
    assert r.headers["retry-after"] == "5"
    assert r.json()["error"]["code"] == "queue_full"


async def test_internal_error_500(tmp_path):
    def boom(user, history, text, now):
        raise RuntimeError("bug")

    async with client_for(tmp_path, boom) as c:
        sid = await new_session(c)
        r = await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal"
    assert "bug" not in r.text


async def test_payload_too_large_413(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.post("/v1/rag/sessions", content=b"x" * 70_000, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


async def test_health(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.get("/health", headers={"Authorization": ""})
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "engine": "openrouter", "adapters": [], "corpus_hash": "abc", "embedder": "fake",
                        "device": "gpu"}


async def test_health_says_cpu_with_llamacpp(tmp_path):
    async with client_for(tmp_path, PACERON_ENGINE="llamacpp") as c:
        r = await c.get("/health", headers={"Authorization": ""})
    assert r.json()["device"] == "cpu"


# --- Admin y pantalla de debug ---------------------------------------------------------------

ADMIN = "admin-token"
ADMIN_AUTH = {"Authorization": f"Bearer {ADMIN}"}


def fake_searcher(query, roles, k):
    return [
        {"id": "pagos-cuota", "title": "Pagar la cuota", "area": "pagos", "role": "runner",
         "score": 1.0, "semantic": 0.8, "lexical": 3.2, "text": f"{query}|{','.join(roles)}|{k}"}
    ]


async def test_admin_trace_requires_admin_token(tmp_path):
    async with client_for(tmp_path, AI_ADMIN_TOKEN=ADMIN) as c:
        sid = await new_session(c)
        r = await c.get(f"/v1/admin/sessions/{sid}/trace")  # token de servicio
        assert r.status_code == 401


async def test_admin_trace_returns_full_messages(tmp_path):
    async with client_for(tmp_path, AI_ADMIN_TOKEN=ADMIN) as c:
        sid = await new_session(c)
        await c.post(f"/v1/rag/sessions/{sid}/messages", json={"text": "hola"})
        r = await c.get(f"/v1/admin/sessions/{sid}/trace", headers=ADMIN_AUTH)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["id"] == sid and body["harness"] == "rag" and body["status"] == "open"
        assert body["user"] == {"name": "Juan Pérez", "roles": ["runner"]}
        assert [m["content"] for m in body["messages"]] == ["<query>hola</query>", A1, "t1", A2]
        assert [m["visible_text"] for m in body["messages"]] == ["hola", None, None, "eco: hola"]


async def test_admin_trace_unknown_session(tmp_path):
    async with client_for(tmp_path, AI_ADMIN_TOKEN=ADMIN) as c:
        r = await c.get("/v1/admin/sessions/nope/trace", headers=ADMIN_AUTH)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "session_not_found"


async def test_admin_search(tmp_path):
    async with client_for(tmp_path, searcher=fake_searcher, AI_ADMIN_TOKEN=ADMIN) as c:
        r = await c.post("/v1/admin/rag/search", json={"query": "cuota", "roles": ["runner"], "k": 5}, headers=ADMIN_AUTH)
        assert r.status_code == 200, r.text
        [hit] = r.json()["results"]
        assert hit["id"] == "pagos-cuota" and hit["text"] == "cuota|runner|5"


async def test_admin_search_validation(tmp_path):
    async with client_for(tmp_path, searcher=fake_searcher, AI_ADMIN_TOKEN=ADMIN) as c:
        for body, field in [
            ({"query": "", "roles": ["runner"]}, "query"),
            ({"query": "x", "roles": []}, "roles"),
            ({"query": "x", "roles": ["admin"]}, "roles.0"),
            ({"query": "x", "roles": ["runner"], "k": 0}, "k"),
            ({"query": "x", "roles": ["runner"], "k": 21}, "k"),
        ]:
            r = await c.post("/v1/admin/rag/search", json=body, headers=ADMIN_AUTH)
            assert r.status_code == 400, body
            assert r.json()["error"]["field"] == field, (body, r.json())


async def test_admin_search_without_index(tmp_path):
    async with client_for(tmp_path, AI_ADMIN_TOKEN=ADMIN) as c:
        r = await c.post("/v1/admin/rag/search", json={"query": "x", "roles": ["runner"]}, headers=ADMIN_AUTH)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "search_unavailable"


async def test_debug_page_off_by_default(tmp_path):
    async with client_for(tmp_path) as c:
        r = await c.get("/debug")
        assert r.status_code == 404


async def test_debug_page_when_enabled(tmp_path):
    async with client_for(tmp_path, PACERON_DEBUG_UI="1") as c:
        r = await c.get("/debug", headers={"Authorization": ""})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert "default-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["cache-control"] == "no-store"
        assert "Paceron" in r.text and TOKEN not in r.text
