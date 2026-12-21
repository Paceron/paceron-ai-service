"""Paso 8: el mismo sandbox de la evaluación, pero contra el modelo servido por el motor de inferencia
(vLLM o llama.cpp, levantado con scripts/levantar_motor.py). Sirve para ver cómo rinde un checkpoint tal
como va a correr en producción, con o sin guardrails.

    python packages/training/experiments/exp_01_rag_sdft/step_08_sandbox_motor.py \
        --motor vllm --url http://127.0.0.1:8099/v1 --adapter rag [--sin-guardrails] [--salida RUTA.jsonl]

El índice usa el embedder en CPU por defecto (la GPU es del motor).
"""

import json
import time
from pathlib import Path

from paceron_common.settings import Settings
from paceron_engine.router import Router
from rag_sdft_01 import sandbox
from rag_sdft_01.run import config_from, load_split, parser


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--motor", choices=["vllm", "llamacpp"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8099/v1")
    ap.add_argument("--adapter", default="rag", help="nombre del LoRA en el motor; 'base' = Qwen sin LoRA")
    ap.add_argument("--sin-guardrails", action="store_true")
    ap.add_argument("--embedder", default="cpu")
    ap.add_argument("--salida")
    args = ap.parse_args()
    cfg = config_from(args)
    cfg.embedder_device = args.embedder

    adapters = () if args.adapter == "base" else (args.adapter,)
    settings = Settings(service_token="local", admin_token="local", engine=args.motor, engine_url=args.url,
                        adapters=adapters, guardrails=not args.sin_guardrails, timeout_s=300)
    client = sandbox.EngineRecorder(Router(settings).client_for("rag"))
    if not client.healthy():
        raise SystemExit(f"El motor no responde en {args.url}")
    agent = sandbox.build_agent(cfg, client)
    _, _, cases = load_split(cfg)

    t0, results = time.time(), []
    for case in cases[: cfg.sandbox_limit or None]:
        r = sandbox.run_case(agent, client, case)
        results.append(r)
        print(f"{'✔' if r['success'] else '✘'} {r['id']}  sintaxis={r['syntax_ok']} herramienta={r['tool_ok']} "
              f"búsqueda={r['retrieval_hit']} close_chat={r['close_chat_ok']}", flush=True)
    summary = sandbox.summarize(results)
    summary.update(motor=args.motor, adapter=args.adapter, guardrails=not args.sin_guardrails,
                   seconds=round(time.time() - t0, 1), tokens_out=client.tokens_out)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.salida:
        out = Path(args.salida)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"→ {out}")


if __name__ == "__main__":
    main()
