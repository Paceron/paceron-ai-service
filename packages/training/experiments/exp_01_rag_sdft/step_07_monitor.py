"""Paso 7 (en el pod): API del monitor de entrenamiento. La página está en apps/training-monitor/.

    setsid nohup uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_07_monitor.py \
        > /workspace/monitor.log 2>&1 < /dev/null &
    grep Token /workspace/monitor.log

Escucha solo en 127.0.0.1: desde la PC se llega con un túnel SSH (ver runbook/runpod-entrenamiento.md).
Imprime un token nuevo cada vez que arranca (o usa PACERON_MONITOR_TOKEN si está definido).
"""

import uvicorn

from rag_sdft_01.monitor_api import create_app, new_token, started_banner
from rag_sdft_01.run import parser


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    args = ap.parse_args()
    if args.overrides:
        raise SystemExit("El monitor no usa --set: los hiperparámetros se eligen al lanzar cada corrida")
    token = new_token()
    app = create_app(token, args.config)
    print(started_banner(args.host, args.port, token), flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
