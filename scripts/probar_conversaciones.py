"""Corre escenarios multiturno por el agente RAG real (DeepSeek por OpenRouter) y guarda la traza completa.

Uso: python -m uv run python scripts/probar_conversaciones.py var/escenarios/refusals.json

Formato del archivo de escenarios (lista):
  {"id": "sandia", "user": "Juan Perez", "roles": ["runner"],
   "date": "2026-12-18 15:03 (America/Argentina/Cordoba)",
   "turns": [{"text": "¿Dónde compro sandía?", "expect": "refused"},
             {"text": "¿Quién fue...?", "expect": "closed"}]}
`expect` es el estado esperado del turno: answered, refused (soft) o closed (hard). Puede faltar.
Cada mensaje del asistente (thinking + tool_call) queda guardado: es la demostración para SDFT.
"""

import json
import re
import sys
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


def _calls(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        if m["role"] != "assistant":
            continue
        tc = _TOOL_CALL.search(m["content"])
        try:
            call = json.loads(tc.group(1)) if tc else {}
        except json.JSONDecodeError:
            call = {}
        name = call.get("name", "?")
        if name == "search_docs":
            out.append(f"search_docs({call['arguments'].get('query', '')!r})")
        elif name == "refuse":
            out.append(f"refuse(close_chat={call['arguments'].get('close_chat')})")
        else:
            out.append(name)
    return out


def main() -> None:
    escenarios_path = ROOT / sys.argv[1]
    escenarios = json.loads(escenarios_path.read_text(encoding="utf-8"))

    load_env_file(ROOT / ".env")
    settings = Settings.from_env()
    client = Router(settings).client_for("rag")
    corpus = load_corpus(ROOT / "corpus" / "rag")
    index = Index.build(corpus, BGEM3Embedder(settings.embedder_device), cache_dir=Path(settings.cache).expanduser())
    agent = RagAgent(index, corpus, client,
                     prompt_budget=settings.max_model_len - settings.max_output_tokens,
                     max_output_tokens=settings.max_output_tokens)

    salida = escenarios_path.with_name(f"{escenarios_path.stem}_{RAG_PROMPT_VERSION.replace('@', '')}.jsonl")
    ok_total = 0
    with salida.open("w", encoding="utf-8") as fh:
        for e in escenarios:
            fecha, tz = _DATE.match(e["date"]).groups()
            now = datetime.strptime(fecha, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(tz))
            user = User(e["user"], tuple(e["roles"]), tz)
            history: list[dict] = []
            turnos, ok = [], True
            print(f"\n=== {e['id']} ({e['user']} · {', '.join(e['roles'])})")
            for t in e["turns"]:
                r = agent.reply(user, history, t["text"], now)
                esperado = t.get("expect")
                cumple = esperado is None or r.status == esperado
                ok = ok and cumple
                turnos.append({"text": t["text"], "expect": esperado, "status": r.status, "cumple": cumple,
                               "calls": _calls(r.messages), "respuesta": r.text, "messages": r.messages})
                marca = "✔" if cumple else "✘"
                print(f"> {t['text']}\n  {marca} {r.status} (esperado: {esperado}) · {' → '.join(_calls(r.messages))}\n  {r.text}")
                history = [*history, *r.messages]
                if r.status == "closed":
                    break
            ok_total += ok
            fh.write(json.dumps({**e, "prompt": RAG_PROMPT_VERSION, "ok": ok, "turnos": turnos}, ensure_ascii=False) + "\n")
    print(f"\n{ok_total}/{len(escenarios)} escenarios como se esperaba · {salida.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
