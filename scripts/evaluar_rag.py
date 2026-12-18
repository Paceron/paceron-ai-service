"""Evalúa si el agente RAG (DeepSeek por OpenRouter) busca bien: ¿la sección para la que se generó
cada pregunta aparece en el top 3 de alguna de sus búsquedas?

Uso: python -m uv run python scripts/evaluar_rag.py [--preguntas var/preguntas/preguntas.jsonl]
Usa el mismo prompt, índice y filtro de roles que el servicio. La clave sale del .env; nunca se imprime.
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from paceron_common.settings import Settings, load_env_file
from paceron_engine.router import Router
from paceron_harness.context import User
from paceron_harness.rag.agent import RagAgent
from paceron_harness.rag.corpus import load_corpus
from paceron_harness.rag.embedder import BGEM3Embedder
from paceron_harness.rag.index import Index
from paceron_harness.rag.prompt import RAG_PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \(([^)]+)\)$")
_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.S)
_DOC = re.compile(r'<doc id="([^"]+)"')


class CostClient:
    """Envuelve el cliente para sumar tokens y costo de cada llamada."""

    def __init__(self, inner):
        self.inner, self.cost, self.tokens_in, self.tokens_out = inner, 0.0, 0, 0

    def complete(self, messages, **kw):
        c = self.inner.complete(messages, **kw)
        self.cost += c.cost_usd or 0.0
        self.tokens_in += c.tokens_in
        self.tokens_out += c.tokens_out
        return c

    def healthy(self):
        return self.inner.healthy()


def _searches(messages: list[dict]) -> list[dict]:
    """Pares (consulta, secciones devueltas) en el orden en que el modelo buscó."""
    out, pending = [], None
    for m in messages:
        if m["role"] == "assistant":
            tc = _TOOL_CALL.search(m["content"])
            if not tc:
                continue
            try:
                call = json.loads(tc.group(1))
            except json.JSONDecodeError:
                continue
            if call.get("name") == "search_docs":
                pending = call.get("arguments", {}).get("query", "")
        elif m["role"] == "tool" and pending is not None:
            out.append({"query": pending, "docs": _DOC.findall(m["content"])})
            pending = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preguntas", default="var/preguntas/preguntas.jsonl")
    ap.add_argument("--salida", default=f"var/preguntas/eval_{RAG_PROMPT_VERSION.replace('@', '')}.jsonl")
    args = ap.parse_args()

    load_env_file(ROOT / ".env")
    settings = Settings.from_env()
    client = CostClient(Router(settings).client_for("rag"))
    corpus = load_corpus(ROOT / "corpus" / "rag")
    index = Index.build(corpus, BGEM3Embedder(settings.embedder_device), cache_dir=Path(settings.cache).expanduser())
    agent = RagAgent(index, corpus, client,
                     prompt_budget=settings.max_model_len - settings.max_output_tokens,
                     max_output_tokens=settings.max_output_tokens)

    filas = [json.loads(line) for line in (ROOT / args.preguntas).read_text(encoding="utf-8").splitlines() if line.strip()]
    salida = ROOT / args.salida
    resultados = []
    with salida.open("w", encoding="utf-8") as fh:
        for i, f in enumerate(filas, 1):
            fecha, tz = _DATE.match(f["date"]).groups()
            now = datetime.strptime(fecha, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(tz))
            user = User(f["user"], tuple(f["roles"]), tz)
            r = agent.reply(user, [], f["pregunta"], now)
            busquedas = _searches(r.messages)
            target = f["section"]
            primera = bool(busquedas) and target in busquedas[0]["docs"]
            alguna = any(target in b["docs"] for b in busquedas)
            res = {"section": target, "section_role": f["section_role"], "user": f["user"], "roles": f["roles"],
                   "pregunta": f["pregunta"], "status": r.status, "error": r.error, "busquedas": busquedas,
                   "hit_primera": primera, "hit_alguna": alguna, "respuesta": r.text,
                   "messages": r.messages}
            resultados.append(res)
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            marca = "✔" if primera else ("~" if alguna else "✘")
            print(f"[{i:>2}/{len(filas)}] {marca} {target:<38} {len(busquedas)} búsq. · {r.status}")

    n = len(resultados)
    p = sum(r["hit_primera"] for r in resultados)
    a = sum(r["hit_alguna"] for r in resultados)
    sin = sum(not r["busquedas"] for r in resultados)
    print(f"\nPrompt {RAG_PROMPT_VERSION} · {n} preguntas")
    print(f"Hit@3 en la primera búsqueda: {p}/{n} ({100 * p / n:.0f}%)")
    print(f"Hit@3 en alguna búsqueda:     {a}/{n} ({100 * a / n:.0f}%)")
    print(f"Sin ninguna búsqueda:          {sin}")
    print(f"Tokens: {client.tokens_in} in / {client.tokens_out} out · costo aprox. US$ {client.cost:.4f}")
    print(f"Detalle: {salida.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
