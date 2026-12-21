"""API de negocio: sesiones de chat por harness, con auth, errores uniformes y control de carga."""

from __future__ import annotations

import hmac
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from typing import Annotated, Literal

import anyio
import anyio.to_thread
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from paceron_common.messages import Message
from paceron_common.settings import Settings
from paceron_engine.clients import EngineError
from paceron_harness.context import User
from paceron_harness.rag.agent import RagResult
from paceron_harness.store import SessionStore

log = logging.getLogger(__name__)

AgentFn = Callable[[User, list[Message], str, datetime], RagResult]
# (query, roles, k) -> resultados con puntajes; lo usa el buscador del admin.
SearchFn = Callable[[str, list[str], int], list[dict]]

MAX_BODY_BYTES = 64 * 1024
RETRY_AFTER_S = "5"
# La pantalla de debug es un HTML estático: no trae datos ni tokens, los pide con fetch al mismo origen.
DEBUG_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
        "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


THINKING = re.compile(r"<thinking>(.*?)</thinking>", re.S)


def thinking_of(messages: list[Message]) -> list[str]:
    """Los <thinking> del turno, en orden, para mostrarlos plegados en el chat."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            out += [t.strip() for t in THINKING.findall(m["content"]) if t.strip()]
    return out


def visible_with_thinking(trace: list[dict]) -> list[dict]:
    """Los mensajes visibles de una sesión; cada respuesta lleva el razonamiento de su turno."""
    out, pending = [], []
    for m in trace:
        if m["role"] == "assistant":
            pending += [t.strip() for t in THINKING.findall(m["content"]) if t.strip()]
        if m["visible_text"] is None:
            continue
        item = {"role": m["role"], "text": m["visible_text"], "created_at": m["created_at"]}
        if m["role"] != "user":
            item["thinking"] = pending
        out.append(item)
        pending = []
    return out


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, field: str | None = None, headers=None):
        super().__init__(message)
        self.status, self.code, self.message, self.field, self.headers = status, code, message, field, headers


def _error(status: int, code: str, message: str, field: str | None = None, headers=None) -> JSONResponse:
    body: dict = {"code": code, "message": message}
    if field:
        body["field"] = field
    return JSONResponse({"error": body}, status_code=status, headers=headers)


# --- Cuerpos de los pedidos --------------------------------------------------------------------

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class UserIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    roles: list[Literal["runner", "trainer"]] = Field(min_length=1, max_length=2)

    @field_validator("roles")
    @classmethod
    def _unique(cls, roles: list[str]) -> list[str]:
        if len(set(roles)) != len(roles):
            raise ValueError("roles repetidos")
        return roles


class NewSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: UserIn


class NewMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class SearchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    roles: list[Literal["runner", "trainer"]] = Field(min_length=1, max_length=2)
    k: int = Field(default=3, ge=1, le=20)


# --- App ---------------------------------------------------------------------------------------


def create_app(
    settings: Settings,
    agents: dict[str, AgentFn],
    store: SessionStore,
    *,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    engine_healthy: Callable[[], bool] = lambda: True,
    info: dict | None = None,
    searcher: SearchFn | None = None,
) -> FastAPI:
    app = FastAPI(title="Paceron AI", docs_url=None, redoc_url=None, openapi_url=None)
    info = dict(info or {})
    busy_sessions: set[str] = set()
    pending: dict[str, int] = {h: 0 for h in agents}
    limiters: dict[str, anyio.CapacityLimiter] = {}

    def limiter(harness: str) -> anyio.CapacityLimiter:
        if harness not in limiters:
            limiters[harness] = anyio.CapacityLimiter(settings.parallel)
        return limiters[harness]

    # --- Middleware: tamaño del cuerpo y auth ---

    @app.middleware("http")
    async def guard(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return _error(413, "payload_too_large", "El cuerpo del pedido es demasiado grande.")
        path = request.url.path
        if path.startswith("/v1/"):
            expected = settings.admin_token if path.startswith("/v1/admin/") else settings.service_token
            header = request.headers.get("authorization", "")
            token = header[7:] if header.startswith("Bearer ") else ""
            if not hmac.compare_digest(token.encode(), expected.encode()):
                return _error(401, "unauthorized", "Token inválido o ausente.")
        return await call_next(request)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return _error(e.status, e.code, e.message, e.field, e.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        loc = [str(p) for p in first.get("loc", ()) if p != "body"]
        field = ".".join(loc) or None
        return _error(400, "validation_error", first.get("msg", "Pedido inválido."), field)

    @app.exception_handler(Exception)
    async def _internal(_: Request, e: Exception):
        log.exception("Error interno: %s", e)
        return _error(500, "internal", "Error interno del servicio.")

    # --- Helpers ---

    def agent_for(harness: str) -> AgentFn:
        agent = agents.get(harness)
        if agent is None:
            raise ApiError(404, "unknown_harness", f"No existe el harness {harness!r}.")
        return agent

    def session_for(harness: str, sid: str):
        row = store.session(sid)
        if row is None or row.harness != harness:
            raise ApiError(404, "session_not_found", "La sesión no existe.")
        return row

    # --- Endpoints ---

    @app.get("/health")
    async def health():
        ok = await anyio.to_thread.run_sync(engine_healthy)
        return JSONResponse({"status": "ok" if ok else "degraded", **info, "device": settings.device},
                            status_code=200 if ok else 503)

    # --- Admin: trazas y buscador (token de admin) ---

    @app.get("/v1/admin/sessions/{sid}/trace")
    async def admin_trace(sid: str):
        row = store.session(sid)
        if row is None:
            raise ApiError(404, "session_not_found", "La sesión no existe.")
        return {
            "id": row.id,
            "harness": row.harness,
            "status": row.status,
            "user": {"name": row.user.name, "roles": list(row.user.roles)},
            "messages": store.trace(sid),
        }

    @app.post("/v1/admin/rag/search")
    async def admin_search(body: SearchIn):
        if searcher is None:
            raise ApiError(404, "search_unavailable", "Este servicio no tiene índice de búsqueda cargado.")
        results = await anyio.to_thread.run_sync(lambda: searcher(body.query, list(body.roles), body.k))
        return {"results": results}

    # --- Pantalla de debug (solo con PACERON_DEBUG_UI=1) ---

    @app.get("/debug")
    async def debug_page():
        if not settings.debug_ui:
            raise ApiError(404, "not_found", "No encontrado.")
        html = files("paceron_harness").joinpath("debug.html").read_text(encoding="utf-8")
        return HTMLResponse(html, headers=DEBUG_HEADERS)

    @app.post("/v1/{harness}/sessions", status_code=201)
    async def create_session(harness: str, body: NewSession):
        agent_for(harness)
        sid = store.create_session(harness, User(body.user.name, tuple(body.user.roles)))
        return {"id": sid, "status": "open"}

    @app.get("/v1/{harness}/sessions/{sid}")
    async def get_session(harness: str, sid: str):
        agent_for(harness)
        row = session_for(harness, sid)
        return {"id": row.id, "status": row.status, "messages": visible_with_thinking(store.trace(sid))}

    @app.post("/v1/{harness}/sessions/{sid}/messages")
    async def post_message(harness: str, sid: str, body: NewMessage):
        agent = agent_for(harness)
        text = body.text.strip()
        if not text or len(body.text) > settings.max_text:
            raise ApiError(
                400, "validation_error", f"El texto tiene que tener entre 1 y {settings.max_text} caracteres.", "text"
            )
        row = session_for(harness, sid)
        if row.status == "closed":
            raise ApiError(409, "session_closed", "La sesión está cerrada. Abrí una nueva.")
        if sid in busy_sessions:
            raise ApiError(409, "turn_in_progress", "Todavía estoy respondiendo el mensaje anterior.")
        if pending[harness] >= settings.parallel + settings.max_queue:
            raise ApiError(
                429, "queue_full", "Hay muchas consultas en curso. Probá en unos segundos.",
                headers={"Retry-After": RETRY_AFTER_S},
            )

        busy_sessions.add(sid)
        pending[harness] += 1
        try:
            history = store.history(sid)
            now = clock()

            def run() -> RagResult:
                return agent(row.user, history, text, now)

            try:
                with anyio.fail_after(settings.turn_timeout_s):
                    async with limiter(harness):
                        result = await anyio.to_thread.run_sync(run, abandon_on_cancel=True)
            except TimeoutError:
                raise ApiError(504, "timeout", "El modelo tardó demasiado en responder.") from None
            except EngineError as e:
                if e.timeout:
                    raise ApiError(504, "timeout", "El modelo tardó demasiado en responder.") from None
                if not e.available:
                    raise ApiError(503, "engine_unavailable", "El modelo no está disponible ahora.") from None
                raise ApiError(502, "model_error", "El modelo rechazó el pedido.") from None
            except Exception:
                # Un bug en el agente no tiene que tirar abajo la API ni filtrar detalles.
                log.exception("Error interno en el turno de %s", sid)
                raise ApiError(500, "internal", "Error interno del servicio.") from None

            if result.status == "error":
                log.warning("Turno con error del modelo en %s: %s", sid, result.error)
                raise ApiError(502, "model_error", "El modelo no pudo responder. Probá de nuevo.")

            visible = [None] * len(result.messages)
            if result.messages:
                visible[0] = text
                visible[-1] = result.text
            store.append(sid, result.messages, visible)
            if result.status == "closed":
                store.close(sid)
            return {"status": result.status, "text": result.text, "thinking": thinking_of(result.messages)}
        finally:
            busy_sessions.discard(sid)
            pending[harness] -= 1

    return app
