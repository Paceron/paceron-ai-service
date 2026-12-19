"""Paso 4: (re)arma el reporte HTML de una corrida. Sin argumentos, la última.

    python -m uv run python packages/training/experiments/exp_01_rag_sdft/step_04_report.py [--run RUTA]
"""

from pathlib import Path

from rag_sdft_01.report import build_report
from rag_sdft_01.run import config_from, latest_run, parser


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--run")
    args = ap.parse_args()
    run = Path(args.run) if args.run else latest_run(config_from(args))
    print(f"→ {build_report(run)}")


if __name__ == "__main__":
    main()
