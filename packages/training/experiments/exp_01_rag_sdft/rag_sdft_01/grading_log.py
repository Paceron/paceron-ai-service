"""Registro de cada grading del teacher sobre una generación del student.

Archivos de una corrida (todos en la carpeta de la corrida):
- gradings_train.jsonl.gz: un registro por ejercicio graduado durante el entrenamiento.
- gradings_eval.jsonl.gz: lo mismo sobre los ejercicios apartados, en cada evaluación (sin gradiente).
- steps.jsonl: métricas por paso (pérdida, KL por segmento, lr, norma del gradiente, tiempos, VRAM).
- sandbox.jsonl: resumen de cada evaluación en el sandbox del agente; sandbox_step_XXXX.jsonl el detalle.

Registro de grading (una línea):
{"kind", "step", "exercise_id", "demo_tool", "student_text", "demo_text", "n_tokens",
 "kl_mean", "rkl_mean", "loss" (pérdida pesada), "loss_parts": {"forward", "reverse"} o {"jsd"}
 (lo que aporta cada término; suman "loss"), "kl_by_segment", "rkl_by_segment",
 "loss_parts_by_segment": {término: {segmento: media}}, "drift_kl" (solo eval: KL(base ‖ student)),
 "positions": [{"tok", "id", "seg", "w", "kl", "rkl", "loss", "lp_s", "lp_t", "h_s", "h_t",
                "top_s": [[tok, p], ...], "top_t": [[tok, p], ...]}]}
Cada archivo .gz es una secuencia de miembros gzip (uno por registro): si la corrida se corta,
lo escrito hasta ahí se puede leer.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from .segments import token_bytes, token_texts


def _r(x: float, nd: int = 5) -> float:
    return round(float(x), nd)


class TokenText:
    """Texto de un id de token, con caché (el top-k repite mucho los mismos ids)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.cache: dict[int, str] = {}

    def __call__(self, token_id: int) -> str:
        if token_id not in self.cache:
            self.cache[token_id] = token_texts(token_bytes(self.tokenizer, [token_id]))[0]
        return self.cache[token_id]


def build_record(*, kind: str, step: int, exercise: dict, student_text: str, gen_ids: list[int],
                 tokens: list[str], segments: list[str], weights: list[float], stats: dict,
                 text_of: TokenText, extra: dict | None = None) -> dict:
    n = len(gen_ids)
    positions = []
    by_seg: dict[str, list[float]] = defaultdict(list)
    rby_seg: dict[str, list[float]] = defaultdict(list)
    loss_pos = stats.get("loss", stats["kl"])  # sin `loss` (registros viejos): la pérdida era la KL forward
    parts = stats.get("parts") or {"forward": stats["kl"]}
    for i in range(n):
        kl = float(stats["kl"][i])
        by_seg[segments[i]].append(kl)
        rby_seg[segments[i]].append(float(stats["rkl"][i]))
        positions.append({
            "tok": tokens[i], "id": int(gen_ids[i]), "seg": segments[i], "w": _r(weights[i], 3),
            "kl": _r(kl), "rkl": _r(stats["rkl"][i]), "loss": _r(loss_pos[i]),
            "lp_s": _r(stats["lp_s"][i]), "lp_t": _r(stats["lp_t"][i]),
            "h_s": _r(stats["h_s"][i], 4), "h_t": _r(stats["h_t"][i], 4),
            "top_s": [[text_of(int(t)), _r(p, 4)] for t, p in zip(stats["top_s_ids"][i], stats["top_s_p"][i])],
            "top_t": [[text_of(int(t)), _r(p, 4)] for t, p in zip(stats["top_t_ids"][i], stats["top_t_p"][i])],
        })
    kls = [p["kl"] for p in positions]
    rkls = [p["rkl"] for p in positions]
    wsum = sum(weights)

    def wmean(values) -> float | None:
        return _r(sum(float(v) * w for v, w in zip(values, weights)) / wsum) if wsum > 0 else None

    part_by_seg: dict[str, dict[str, float]] = {}
    for name, vals in parts.items():
        acc: dict[str, list[float]] = defaultdict(list)
        for i in range(n):
            acc[segments[i]].append(float(vals[i]))
        part_by_seg[name] = {s: _r(sum(v) / len(v)) for s, v in sorted(acc.items())}
    record = {
        "kind": kind, "step": step, "exercise_id": exercise["id"],
        "demo_tool": exercise.get("meta", {}).get("tool"),
        "student_text": student_text, "demo_text": exercise["demo"]["content"], "n_tokens": n,
        "kl_mean": _r(sum(kls) / n) if n else None,
        "rkl_mean": _r(sum(rkls) / n) if n else None,
        # Pérdida pesada y lo que aporta cada término (suman la pérdida): forward/reverse o jsd.
        "loss": wmean(loss_pos),
        "loss_parts": {name: wmean(vals) for name, vals in parts.items()},
        "kl_by_segment": {s: _r(sum(v) / len(v)) for s, v in sorted(by_seg.items())},
        "rkl_by_segment": {s: _r(sum(v) / len(v)) for s, v in sorted(rby_seg.items())},
        "loss_parts_by_segment": part_by_seg,
        "tokens_by_segment": {s: len(v) for s, v in sorted(by_seg.items())},
        "positions": positions,
    }
    if extra:
        record.update(extra)
    return record


def append_gz(path: Path, record: dict) -> None:
    with gzip.open(path, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_gz(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    except (EOFError, OSError, ValueError):  # cortada o escribiéndose a mitad de un registro: lo que había
        return


def read_jsonl(path: Path) -> list[dict]:
    """Se puede leer mientras se escribe: una última línea a medias se ignora."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out
