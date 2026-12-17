"""CLI `paceron-ai`: levantar la API, probarla y revisar el corpus."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import httpx

DEFAULT_QUESTION = "¿Cómo pago la cuota del equipo?"

log = logging.getLogger("paceron_ai")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="paceron-ai", description="API de IA de Paceron.")
    sub = p.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Levanta la API de negocio.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8100)

    try_ = sub.add_parser("try", help="Manda una pregunta de prueba a una API levantada.")
    try_.add_argument("--url", default="http://127.0.0.1:8100")
    try_.add_argument("--question", default=DEFAULT_QUESTION)
    try_.add_argument("--roles", default="runner", help="Separados por coma: runner,trainer")
    try_.add_argument("--harness", default="rag")

    corpus = sub.add_parser("corpus", help="Herramientas del corpus del RAG.")
    csub = corpus.add_subparsers(dest="corpus_command", required=True)
    validate = csub.add_parser("validate", help="Valida estructura y tamaños.")
    validate.add_argument("--dir", default=None)
    cov = csub.add_parser("coverage", help="Pantallas de la app sin sección en el corpus.")
    cov.add_argument("--dir", default=None)
    cov.add_argument("--front", required=True, help="Ruta al repo del frontend.")
    return p


def main(argv: list[str] | None = None, *, http: httpx.Client | None = None) -> int:
    """`http` permite inyectar un cliente (en los tests, el TestClient de FastAPI)."""
    from paceron_common.settings import load_env_file

    load_env_file()
    args = _parser().parse_args(argv)
    if args.command == "serve":
        return _serve(args)
    if args.command == "try":
        return _try(args, http)
    return _corpus(args)


def main_entry() -> None:
    # La consola de Windows no usa UTF-8 por defecto y rompe las tildes.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())


def _corpus_dir(arg: str | None) -> Path:
    return Path(arg or os.environ.get("PACERON_CORPUS", "corpus/rag"))


def _corpus(args) -> int:
    from paceron_harness.rag.corpus import CorpusError, coverage, load_corpus, validate_corpus

    try:
        corpus = load_corpus(_corpus_dir(args.dir))
    except CorpusError as e:
        print(f"ERROR: {e}")
        return 1

    if args.corpus_command == "validate":
        problems = validate_corpus(corpus)
        for p in problems:
            print(f"- {p}")
        if problems:
            return 1
        print(f"OK: {len(corpus.areas)} áreas, {len(corpus.sections)} secciones (hash {corpus.hash[:12]}).")
        return 0

    front = Path(args.front)
    routes = sorted(
        p.relative_to(front).as_posix()
        for p in (front / "app").rglob("*.jsx")
        # _layout, +html/+not-found y los testbeds no son pantallas que vea un usuario.
        if p.stem != "_layout" and not p.stem.startswith("+") and not p.stem.endswith("-testbed")
    )
    missing = coverage(corpus, routes)
    for r in missing:
        print(f"- {r}")
    if missing:
        print(f"{len(missing)} de {len(routes)} pantallas sin sección.")
        return 1
    print(f"OK: las {len(routes)} pantallas tienen sección.")
    return 0


def _try(args, http: httpx.Client | None) -> int:
    token = os.environ.get("AI_SERVICE_TOKEN", "")
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    headers = {"Authorization": f"Bearer {token}"}
    c = http or httpx.Client(base_url=args.url, timeout=180)
    with c:
        r = c.post(
            f"/v1/{args.harness}/sessions", json={"user": {"name": "Prueba", "roles": roles}}, headers=headers
        )
        if r.status_code != 201:
            print(f"Error al crear la sesión ({r.status_code}): {r.text}")
            return 1
        sid = r.json()["id"]
        r = c.post(f"/v1/{args.harness}/sessions/{sid}/messages", json={"text": args.question}, headers=headers)
        if r.status_code != 200:
            print(f"Error al mandar el mensaje ({r.status_code}): {r.text}")
            return 1
        body = r.json()
    print(f"Pregunta: {args.question}")
    print(f"Estado: {body['status']}")
    print(f"Respuesta: {body['text']}")
    return 0 if body["status"] == "answered" else 1


def _serve(args) -> int:
    import uvicorn

    from paceron_common.settings import Settings
    from paceron_engine.router import Router
    from paceron_harness.api import create_app
    from paceron_harness.rag.agent import RagAgent
    from paceron_harness.rag.corpus import load_corpus, validate_corpus
    from paceron_harness.rag.embedder import BGEM3Embedder
    from paceron_harness.rag.index import Index
    from paceron_harness.store import SessionStore

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    router = Router(settings)
    client = router.client_for("rag")

    corpus = load_corpus(Path(settings.corpus))
    for p in validate_corpus(corpus):
        log.warning("Corpus: %s", p)
    log.info("Cargando BGE-M3 en %s…", settings.embedder_device)
    embedder = BGEM3Embedder(settings.embedder_device)
    index = Index.build(corpus, embedder, cache_dir=Path(settings.cache).expanduser())

    rag = RagAgent(
        index,
        corpus,
        client,
        prompt_budget=settings.max_model_len - settings.max_output_tokens,
        max_output_tokens=settings.max_output_tokens,
    )
    def searcher(query: str, roles: list[str], k: int) -> list[dict]:
        return [
            {
                "id": h.section.id,
                "title": h.section.title,
                "area": h.section.area,
                "role": h.section.role,
                "score": h.score,
                "semantic": h.semantic,
                "lexical": h.lexical,
                "text": h.section.text,
            }
            for h in index.search_scored(query, roles, k)
        ]

    app = create_app(
        settings,
        {"rag": rag.reply},
        SessionStore(settings.db),
        searcher=searcher,
        engine_healthy=client.healthy,
        info={
            "engine": settings.engine,
            "adapters": list(settings.adapters),
            "corpus_hash": corpus.hash[:16],
            "embedder": embedder.name,
        },
    )
    log.info("API en http://%s:%d (motor %s)", args.host, args.port, settings.engine)
    if settings.debug_ui:
        log.warning("Pantalla de debug activa en http://%s:%d/debug (no usar en producción).", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0
