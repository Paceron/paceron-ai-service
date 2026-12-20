"""Paso 5: grid search. Lanza una corrida de step_03_train.py por combinación de grid.yaml y arma
grid_report.html para compararlas.

    # ver qué corridas se lanzarían, sin cargar nada
    python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_05_grid.py --dry-run

    # lanzar (de a 3 en la misma GPU)
    python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_05_grid.py --parallel 3

    # retomar una grilla cortada: saltea las terminadas y relanza las demás
    ... step_05_grid.py --resume grid-20261220-101500

    # solo rehacer la comparación
    ... step_05_grid.py --report grid-20261220-101500

Cancelar: SIGTERM a este proceso (el monitor lo hace con "Cancelar grilla"). No lanza ninguna más y
cancela las que están corriendo, que guardan lo hecho. Después se retoma con --resume.
"""

import json
import os
import signal
import sys
from pathlib import Path

from rag_sdft_01.config import EXPERIMENT_DIR, load_config
from rag_sdft_01.grid import grid_name, is_done, launch, load_grid, plan, set_aside_incomplete
from rag_sdft_01.grid_report import build_grid_report
from rag_sdft_01.progress import grid_lines
from rag_sdft_01.run import load_split, parser


def warm_index(cfg) -> None:
    """Calcula el índice del RAG una vez, antes de lanzar, para que las corridas en paralelo no
    escriban el mismo archivo de caché a la vez. En CPU: el lanzador no ocupa VRAM."""
    from paceron_harness.rag.corpus import load_corpus
    from paceron_harness.rag.embedder import BGEM3Embedder
    from paceron_harness.rag.index import Index

    Index.build(load_corpus(cfg.resolve("corpus/rag")), BGEM3Embedder("cpu"), cache_dir=cfg.resolve(cfg.index_cache))


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--grid", default=str(EXPERIMENT_DIR / "grid.yaml"))
    ap.add_argument("--parallel", type=int, default=None, help="pisa `parallel` de grid.yaml")
    ap.add_argument("--dry-run", action="store_true", help="muestra las corridas y sale")
    ap.add_argument("--resume", metavar="NOMBRE", help="retoma la grilla NOMBRE")
    ap.add_argument("--report", metavar="NOMBRE", help="solo rearma grid_report.html de la grilla NOMBRE")
    args = ap.parse_args()

    base = load_config(args.config, args.overrides)
    runs_dir = base.resolve(base.output_dir) / "runs"
    if args.report:
        print(f"Reporte: {build_grid_report(runs_dir / args.report)}")
        return

    spec = load_grid(args.grid)
    parallel = args.parallel or int(spec.parallel)
    name = args.resume or grid_name(spec)
    grid_dir = runs_dir / name
    items = plan(spec, name)
    # Valida cada combinación como la va a leer step_03 (claves y tipos) antes de lanzar nada.
    for it in items:
        load_config(args.config, args.overrides + it["overrides"])

    print(f"Grilla {name}: {len(items)} corridas, de a {parallel} a la vez")
    for it in items:
        print(f"  {it['label']}: " + " ".join(it["overrides"]))
    if args.dry_run:
        return

    load_split(base)  # falla temprano si falta step_01
    if args.resume:
        if not grid_dir.exists():
            raise SystemExit(f"No existe {grid_dir}")
        for it in items:
            moved = set_aside_incomplete(grid_dir / it["label"])
            if moved:
                print(f"  ↷ {it['label']} estaba cortada: la dejo en {moved.name} y la relanzo")
        items = [it for it in items if not is_done(grid_dir / it["label"])]
        print(f"Faltan {len(items)} corridas")
    elif grid_dir.exists():
        raise SystemExit(f"La grilla {grid_dir} ya existe: usá --resume {name} u otro name")
    grid_dir.mkdir(parents=True, exist_ok=True)
    (grid_dir / "grid.json").write_text(json.dumps(
        {"name": name, "grid": spec.grid, "common": spec.common, "parallel": parallel,
         "config": str(args.config), "overrides": args.overrides, "launcher_pid": os.getpid(),
         "runs": [{"label": it["label"], "overrides": it["overrides"]} for it in plan(spec, name)]},
        indent=2, ensure_ascii=False), encoding="utf-8")

    print("Preparando el índice del RAG (una sola vez)…", flush=True)
    warm_index(base)

    stop = {"asked": False}
    signal.signal(signal.SIGTERM, lambda signum, frame: stop.update(asked=True))

    train_script = str(EXPERIMENT_DIR / "step_03_train.py")
    jobs = [{"label": it["label"],
             "cmd": [sys.executable, train_script, "--config", str(args.config),
                     *[a for o in args.overrides + it["overrides"] for a in ("--set", o)]]}
            for it in items]
    results = launch(jobs, parallel, grid_dir / "logs", on_finish=lambda _: build_grid_report(grid_dir),
                     stagger_seconds=float(spec.stagger_seconds) if parallel > 1 else 0.0,
                     should_stop=lambda: stop["asked"],
                     on_tick=lambda: print("\n" + "\n".join(grid_lines(grid_dir)) + "\n", flush=True))
    report = build_grid_report(grid_dir)
    failed = [r["label"] for r in results if r["returncode"] != 0]
    print(f"\n{'Cancelada' if stop['asked'] else 'Listo'}. Comparación: {report}")
    if stop["asked"]:
        print(f"Retomá con --resume {name}")
        sys.exit(1)
    if failed:
        print(f"Fallaron {len(failed)}: {', '.join(failed)}. Retomá con --resume {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
