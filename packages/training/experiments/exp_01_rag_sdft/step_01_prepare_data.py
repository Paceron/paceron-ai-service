"""Paso 1: separa los ejercicios en entrenamiento y evaluación (por traza) y arma los casos del sandbox.

    python -m uv run python packages/training/experiments/exp_01_rag_sdft/step_01_prepare_data.py

Escribe en <output_dir>/data/: train.jsonl, eval.jsonl, sandbox_cases.jsonl y stats.json (largos en
tokens con el tokenizer de Qwen: avisa si algo no entra en el presupuesto del agente).
No necesita GPU: solo baja el tokenizer.
"""

import json
from collections import Counter
from pathlib import Path

from rag_sdft_01.data import (encode, read_jsonl, sandbox_cases, split_by_trace, student_messages,
                              teacher_messages, trace_id, write_jsonl)
from rag_sdft_01.run import config_from, data_dir, parser


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--sin-tokenizer", action="store_true", help="no calcula largos en tokens")
    args = ap.parse_args()
    cfg = config_from(args)

    exercises = read_jsonl(cfg.resolve(cfg.dataset))
    train, held = split_by_trace(exercises, cfg.eval_fraction, cfg.seed)
    questions = read_jsonl(cfg.resolve(cfg.questions))
    scenarios = {Path(p).stem: json.loads(cfg.resolve(p).read_text(encoding="utf-8")) for p in cfg.scenarios}
    cases = sandbox_cases({trace_id(e["id"]) for e in held}, {trace_id(e["id"]) for e in train}, questions, scenarios)

    out = data_dir(cfg)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "eval.jsonl", held)
    write_jsonl(out / "sandbox_cases.jsonl", cases)

    stats = {
        "ejercicios": {"train": len(train), "eval": len(held)},
        "trazas": {"train": len({trace_id(e["id"]) for e in train}), "eval": len({trace_id(e["id"]) for e in held})},
        "demo_tool": {"train": Counter(e["meta"]["tool"] for e in train), "eval": Counter(e["meta"]["tool"] for e in held)},
        "sandbox": Counter(c["kind"] for c in cases),
        "sandbox_ids": [c["id"] for c in cases],
    }
    if not args.sin_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.model_name)
        lens = {"student": [], "teacher": [], "demo": []}
        over = []
        for e in train + held:
            s = len(encode(tok, student_messages(e)))
            t = len(encode(tok, teacher_messages(e, cfg.demo_placement)))
            d = len(tok(e["demo"]["content"], add_special_tokens=False)["input_ids"])
            lens["student"].append(s), lens["teacher"].append(t), lens["demo"].append(d)
            if s > cfg.prompt_budget or t + cfg.max_new_tokens > cfg.max_model_len + cfg.teacher_extra_tokens:
                over.append(e["id"])
        stats["tokens"] = {k: {"max": max(v), "media": round(sum(v) / len(v))} for k, v in lens.items()}
        stats["no_entran"] = over
        stats["limites"] = {"max_new_tokens": cfg.max_new_tokens, "max_model_len": cfg.max_model_len,
                            "prompt_budget": cfg.prompt_budget}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
