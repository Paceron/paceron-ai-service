"""Paso 3: entrenamiento SDFT. Evalúa al principio (modelo base), cada `eval_every` pasos y al final.

    python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_03_train.py \
        --set run_name=r16-c64

Salidas en <output_dir>/runs/<run_name>/ (ver README): config.json, steps.jsonl, evals.jsonl,
gradings_train.jsonl.gz, gradings_eval.jsonl.gz, sandbox_step_XXXX.jsonl, report.html, adapter/.
"""

import time

from rag_sdft_01.model import Adapters, load_backbone
from rag_sdft_01.progress import Progress
from rag_sdft_01.report import build_report
from rag_sdft_01.run import config_from, load_split, new_run_dir, parser, set_seed
from rag_sdft_01.trainer import SDFTTrainer


def main() -> None:
    cfg = config_from(parser(__doc__).parse_args())
    set_seed(cfg.seed)
    train, held, cases = load_split(cfg)
    run_dir = new_run_dir(cfg)
    print(f"Corrida: {run_dir}")
    print(f"Ejercicios: {len(train)} entrenamiento · {len(held)} evaluación · {len(cases)} casos de sandbox")
    print(f"Topes (iguales al agente): max_new_tokens={cfg.max_new_tokens} · prompt_budget={cfg.prompt_budget}")

    t0 = time.time()
    progress = Progress(run_dir, cfg.steps, cfg.eval_every, cfg.eval_at_start)
    progress.set_phase("cargando el modelo")
    model, tokenizer = load_backbone(cfg)
    adapters = Adapters(model, cfg)
    print(f"Modelo cargado en {time.time() - t0:.0f}s · parámetros entrenables: "
          f"{sum(p.numel() for p in adapters.trainable_parameters()):,}")

    trainer = SDFTTrainer(adapters, tokenizer, cfg, train, held, cases, run_dir, report_fn=build_report)
    trainer.progress = progress
    trainer.train()
    print(f"\nListo en {(time.time() - t0) / 60:.1f} min · reporte: {run_dir / 'report.html'}")


if __name__ == "__main__":
    main()
