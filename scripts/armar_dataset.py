"""Arma los ejercicios SDFT del harness RAG a partir de las trazas guardadas.

Uso:
  python -m uv run python scripts/armar_dataset.py \
      --eval var/preguntas/eval_rag8.jsonl \
      --escenarios var/escenarios/refusals_rag8.jsonl var/escenarios/no_documentadas_rag8.jsonl \
      --excluir var/dataset/excluir.json

Reglas:
- Solo entran trazas que siguieron el camino esperado: en la evaluación, respondió y alguna búsqueda
  trajo la sección; en los escenarios, cada turno terminó en el estado esperado.
- Si encontró la sección tras varias búsquedas, queda solo la última que la trajo. En los escenarios
  (refusals, no documentadas) se guardan todos los intentos.
- `excluir.json`: lista de {"id": "...", "motivo": "..."} con trazas descartadas a mano.
- Se descarta el ejercicio cuyo thinking pasa MAX_THINKING_WORDS (el límite del prompt).
- Se marca `needs_review` cuando, tras recortar, el thinking habla de una búsqueda que ya no está.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from paceron_harness.rag.corpus import load_corpus
from paceron_harness.rag.prompt import RAG_PROMPT_VERSION, rag_system
from paceron_training.exercises import (
    MAX_THINKING_WORDS,
    exercises,
    mentions_earlier_search,
    thinking,
    thinking_words,
    tool_name,
    trim_turn,
)

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _traces(args) -> list[dict]:
    """Normaliza todo a {id, source, ok, turns: [(messages, target, found)]}."""
    out = []
    if args.eval:
        for r in _read(args.eval):
            if "messages" not in r:
                raise SystemExit(f"{args.eval} no tiene los mensajes completos: volvé a correr evaluar_rag.py")
            out.append({
                "id": f"eval:{r['section']}", "source": "eval",
                "ok": r["status"] == "answered" and r["hit_alguna"],
                "why": "" if r["hit_alguna"] else "ninguna búsqueda trajo la sección",
                "turns": [(r["messages"], r["section"], r["hit_alguna"])],
            })
    for path in args.escenarios:
        source = Path(path).stem.rsplit("_", 1)[0]
        for e in _read(path):
            out.append({
                "id": f"{source}:{e['id']}", "source": source, "ok": e["ok"],
                "why": "" if e["ok"] else "algún turno no terminó como se esperaba",
                "turns": [(t["messages"], None, False) for t in e["turnos"]],
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval")
    ap.add_argument("--escenarios", nargs="*", default=[])
    ap.add_argument("--excluir")
    ap.add_argument("--salida", default="var/dataset/rag_ejercicios.jsonl")
    args = ap.parse_args()

    system = {"role": "system", "content": rag_system(load_corpus(ROOT / "corpus" / "rag"))}
    excluir = {x["id"]: x["motivo"] for x in json.loads((ROOT / args.excluir).read_text(encoding="utf-8"))} if args.excluir else {}

    salida = ROOT / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    stats, descartes, revisar = Counter(), [], []
    with salida.open("w", encoding="utf-8") as fh:
        for tr in _traces(args):
            if tr["id"] in excluir:
                descartes.append((tr["id"], f"excluida a mano: {excluir[tr['id']]}"))
                continue
            if not tr["ok"]:
                descartes.append((tr["id"], tr["why"]))
                continue
            turns, trimmed_any = [], False
            for messages, target, found in tr["turns"]:
                t, trimmed = trim_turn(messages, target, found)
                turns.append(t)
                trimmed_any |= trimmed
            stats["trazas"] += 1
            stats["recortadas"] += trimmed_any
            for k, ex in enumerate(exercises(system, turns)):
                name = tool_name(ex["demo"])
                if thinking_words(ex["demo"]) > MAX_THINKING_WORDS:
                    descartes.append((f"{tr['id']}:{k}", f"thinking de {thinking_words(ex['demo'])} palabras"))
                    continue
                flag = trimmed_any and mentions_earlier_search(thinking(ex["demo"]))
                row = {
                    "id": f"{tr['id']}:{k}", "source": tr["source"], "prompt": RAG_PROMPT_VERSION,
                    "prefix": ex["prefix"], "demo": ex["demo"],
                    "meta": {"tool": name, "trimmed": trimmed_any, "needs_review": flag},
                }
                if flag:
                    revisar.append((row["id"], thinking(ex["demo"])))
                stats[f"demo:{name}"] += 1
                stats["ejercicios"] += 1
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Prompt {RAG_PROMPT_VERSION}")
    print(f"Trazas aceptadas: {stats['trazas']} (recortadas: {stats['recortadas']}) · descartadas: {len(descartes)}")
    print(f"Ejercicios: {stats['ejercicios']} · " + " · ".join(f"{k[5:]} {v}" for k, v in sorted(stats.items()) if k.startswith("demo:")))
    for i, why in descartes:
        print(f"  descartada {i}: {why}")
    for i, th in revisar:
        print(f"  revisar {i}: {th}")
    print(f"→ {salida.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
