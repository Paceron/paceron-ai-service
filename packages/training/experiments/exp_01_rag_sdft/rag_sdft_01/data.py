"""Ejercicios SDFT (de scripts/armar_dataset.py), split por traza, prompts del student y del teacher,
y casos del sandbox de evaluación.

Ejercicio: {"id": "eval:cuenta-perfil:1", "source", "prefix": [mensajes], "demo": {mensaje de DeepSeek}}.
- Student: ve solo el prefijo (system + conversación hasta ese punto).
- Teacher: ve el prefijo + la demostración de ESE mismo ejercicio (metodología de Juan; en exp-01
  eran 3 demos de otros perfiles).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

DEMO_TEMPLATE = (
    "<demonstration>\n{demo}\n</demonstration>\n"
    "This is an example of a correct next message for this conversation. "
    "Now write your own next message: one <thinking> and exactly one <tool_call>."
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))


def trace_id(exercise_id: str) -> str:
    """eval:cuenta-perfil:1 -> eval:cuenta-perfil (todos los ejercicios de una traza van juntos)."""
    return exercise_id.rsplit(":", 1)[0]


def source_of(trace: str) -> str:
    return trace.split(":", 1)[0]


def split_by_trace(exercises: list[dict], eval_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Separa por traza (nunca parte una conversación) y estratifica por fuente.

    Una fuente con menos de 3 trazas va entera a entrenamiento.
    """
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for ex in exercises:
        by_trace[trace_id(ex["id"])].append(ex)
    by_source: dict[str, list[str]] = defaultdict(list)
    for t in sorted(by_trace):
        by_source[source_of(t)].append(t)
    rng = random.Random(seed)
    eval_traces: set[str] = set()
    for source in sorted(by_source):
        traces = by_source[source]
        if len(traces) < 3:
            continue
        rng.shuffle(traces)
        n = max(1, round(len(traces) * eval_fraction))
        eval_traces.update(traces[:n])
    train = [ex for t in sorted(by_trace) if t not in eval_traces for ex in by_trace[t]]
    held = [ex for t in sorted(by_trace) if t in eval_traces for ex in by_trace[t]]
    return train, held


def student_messages(ex: dict) -> list[dict]:
    return [dict(m) for m in ex["prefix"]]


def teacher_messages(ex: dict, placement: str = "extra_user") -> list[dict]:
    hint = DEMO_TEMPLATE.format(demo=ex["demo"]["content"])
    msgs = student_messages(ex)
    if placement == "extra_user":
        return [*msgs, {"role": "user", "content": hint}]
    if placement == "system":
        msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n\n" + hint}
        return msgs
    raise ValueError(placement)


def render(tokenizer, messages: list[dict]) -> str:
    """Mismo render que ve Qwen en inferencia: chat template + prompt de generación.

    El rol `tool` lo renderiza el template de Qwen como <tool_response> dentro de un turno user,
    igual que paceron_common.messages.to_provider cuando el proveedor no soporta `tool`.
    """
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer(render(tokenizer, messages), add_special_tokens=False)["input_ids"]


# ---------------------------------------------------------------------------
# Sandbox: casos que corren por el agente RAG real (índice BGE-M3 + BM25, herramientas reales)
# ---------------------------------------------------------------------------


def sandbox_cases(eval_traces: set[str], train_traces: set[str], questions: list[dict],
                  scenarios: dict[str, list[dict]]) -> list[dict]:
    """Casos de evaluación: todo lo que no se entrena. Las trazas apartadas + las preguntas y
    escenarios sin traza de entrenamiento (DeepSeek no los resolvió bien o se excluyeron a mano).

    Caso: {"id", "kind", "user", "roles", "date", "target_section", "turns": [{"text", "expect"}]}
    expect: answered | refused (refuse con close_chat=false) | closed (refuse con close_chat=true).
    """
    cases: list[dict] = []
    seen: set[str] = set()
    for q in questions:
        tid = f"eval:{q['section']}"
        if tid in train_traces or tid in seen:
            continue
        seen.add(tid)
        cases.append({
            "id": tid, "kind": "question", "user": q["user"], "roles": q["roles"], "date": q["date"],
            "target_section": q["section"],
            "turns": [{"text": q["pregunta"], "expect": "answered"}],
        })
    for source, items in scenarios.items():
        for sc in items:
            tid = f"{source}:{sc['id']}"
            if tid in train_traces:
                continue
            cases.append({
                "id": tid, "kind": source, "user": sc["user"], "roles": sc["roles"], "date": sc["date"],
                "target_section": None,
                "turns": [{"text": t["text"], "expect": t["expect"]} for t in sc["turns"]],
            })
    return cases


def with_extra_sections(cases: list[dict], extra: dict[str, list[str]]) -> list[dict]:
    """Agrega `target_sections`: la sección esperada más las que traen la misma información
    (config `sandbox_extra_sections`). Traer cualquiera de ellas cuenta como acierto de búsqueda."""
    out = []
    for c in cases:
        target = c.get("target_section")
        sections = [target] if target else []
        sections += [s for s in extra.get(target, []) if s not in sections] if target else []
        out.append({**c, "target_sections": sections})
    return out
