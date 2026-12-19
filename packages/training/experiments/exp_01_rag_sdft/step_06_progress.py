"""Paso 6 (en cualquier momento): barras de progreso de una corrida o de una grilla entera.

    # la última corrida o grilla que se tocó, refrescando cada 10 s (Ctrl+C para salir)
    python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_06_progress.py

    # una en particular, una sola vez
    ... step_06_progress.py grid-20261220-101500 --once

Lee el progress.json que escribe cada corrida. Las corridas de antes de que existiera (sin
progress.json) muestran solo los pasos hechos.
"""

import sys
import time
from pathlib import Path

from rag_sdft_01.progress import grid_lines, render_line, run_status
from rag_sdft_01.run import config_from, parser


def latest(runs_dir: Path) -> Path:
    cands = [p for p in runs_dir.iterdir() if p.is_dir() and ((p / "grid.json").exists() or (p / "config.json").exists())]
    if not cands:
        raise SystemExit(f"No hay corridas en {runs_dir}")
    return max(cands, key=lambda p: max((f.stat().st_mtime for f in p.rglob("*") if f.is_file()), default=0))


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("name", nargs="?", help="corrida o grilla (carpeta dentro de runs/); por defecto la última")
    ap.add_argument("--once", action="store_true", help="muestra una vez y sale")
    ap.add_argument("--every", type=float, default=10.0, help="segundos entre refrescos")
    args = ap.parse_args()
    runs_dir = config_from(args).resolve(config_from(args).output_dir) / "runs"
    target = runs_dir / args.name if args.name else latest(runs_dir)
    if not target.exists():
        raise SystemExit(f"No existe {target}")
    while True:
        lines = grid_lines(target) if (target / "grid.json").exists() else [render_line(run_status(target))]
        if not args.once:
            sys.stdout.write("\x1b[2J\x1b[H")  # limpia la pantalla
        print("\n".join(lines), flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
