"""API del monitor de entrenamiento: corre en el pod y la consulta la página local
(apps/training-monitor/) a través de un túnel SSH.

- Escucha en 127.0.0.1 (step_07_monitor.py): desde afuera solo se llega con el túnel.
- Todo, menos /api/health, pide `Authorization: Bearer <token>`. El token lo genera step_07 al
  arrancar (o sale de PACERON_MONITOR_TOKEN); no se guarda en ningún archivo.
- Lanzar corridas: solo step_03_train.py y step_05_grid.py, con hiperparámetros que valida el mismo
  load_config que usa el entrenamiento. Las claves con rutas (datos, salidas) no se pueden cambiar.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import grading_log as glog
from .config import EXPERIMENT_DIR, REPO_ROOT, Config, load_config
from .grid import _yaml_value, load_grid, plan
from .progress import run_status

NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,79}$")  # sin "." al principio: nada de ".."
# Rutas y nombres: no se tocan desde la página (no tiene sentido y abre la puerta a escribir donde no va).
LOCKED = {"run_name", "dataset", "questions", "scenarios", "output_dir", "index_cache"}
SUMMARY_KEYS = ("steps", "lora_r", "ema_decay", "learning_rate", "loss", "loss_mix", "queries_per_batch",
                "warmup_steps", "eval_every", "seed")


class LaunchRun(BaseModel):
    run_name: str
    overrides: dict = Field(default_factory=dict)


class LaunchGrid(BaseModel):
    name: str
    parallel: int = 1
    stagger_seconds: float = 60.0
    common: dict = Field(default_factory=dict)
    grid: dict


def popen_launcher(cmd: list[str], log_path: Path) -> int:
    """Proceso aparte, en su propia sesión: sigue aunque la API se caiga o se reinicie."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    return proc.pid


def gpu_status() -> list[dict] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        name, util, used, total = (x.strip() for x in line.split(","))
        gpus.append({"name": name, "util": int(util), "mem_used_mb": int(used), "mem_total_mb": int(total)})
    return gpus


def create_app(token: str, config_path: str | Path | None = None, launcher=popen_launcher) -> FastAPI:
    base = load_config(config_path)
    runs_dir = base.resolve(base.output_dir) / "runs"
    logs_dir = base.resolve(base.output_dir) / "logs"
    grids_dir = base.resolve(base.output_dir) / "grids"
    app = FastAPI(title="Monitor de entrenamiento · exp_01_rag_sdft", docs_url=None, redoc_url=None)
    # La página se abre desde file:// o localhost: cualquier origen, pero sin cookies (el token va en un header).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"])

    def auth(request: Request) -> None:
        given = request.headers.get("authorization", "")
        if not given.startswith("Bearer ") or not secrets.compare_digest(given[7:].encode(), token.encode()):
            raise HTTPException(401, "Token inválido")

    guarded = [Depends(auth)]

    # -- lectura ---------------------------------------------------------------------------
    def run_dir(name: str) -> Path:
        parts = name.split("/")
        if not 1 <= len(parts) <= 2 or not all(NAME.match(p) for p in parts):
            raise HTTPException(400, "Nombre de corrida inválido")
        d = runs_dir.joinpath(*parts)
        if not (d / "config.json").exists():
            raise HTTPException(404, f"No existe la corrida {name}")
        return d

    def summary(d: Path, name: str) -> dict:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        return {"kind": "run", "name": name, "status": run_status(d),
                "config": {k: cfg.get(k) for k in SUMMARY_KEYS}, "has_report": (d / "report.html").exists(),
                "mtime": _mtime(d)}

    def list_runs() -> list[dict]:
        if not runs_dir.exists():
            return []
        items = []
        for d in runs_dir.iterdir():
            if not d.is_dir() or not NAME.match(d.name):
                continue
            if (d / "grid.json").exists():
                meta = json.loads((d / "grid.json").read_text(encoding="utf-8"))
                children = []
                for r in meta.get("runs", []):
                    c = d / r["label"]
                    children.append(summary(c, f"{d.name}/{r['label']}") if (c / "config.json").exists()
                                    else {"kind": "run", "name": f"{d.name}/{r['label']}", "queued": True})
                items.append({"kind": "grid", "name": d.name, "grid": meta.get("grid"), "common": meta.get("common"),
                              "parallel": meta.get("parallel"), "runs": children, "mtime": _mtime(d),
                              "has_report": (d / "grid_report.html").exists()})
            elif (d / "config.json").exists():
                items.append(summary(d, d.name))
        return sorted(items, key=lambda x: x["mtime"], reverse=True)

    def detail(name: str) -> dict:
        d = run_dir(name)
        return {**summary(d, name), "config": json.loads((d / "config.json").read_text(encoding="utf-8")),
                "steps": glog.read_jsonl(d / "steps.jsonl"), "evals": glog.read_jsonl(d / "evals.jsonl")}

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/runs", dependencies=guarded)
    def runs() -> list[dict]:
        return list_runs()

    @app.get("/api/runs/{name:path}/log", dependencies=guarded)
    def log(name: str, lines: int = 200) -> dict:
        d = run_dir(name)
        cands = [logs_dir / f"{name}.log", d.parent / "logs" / f"{d.name}.log"]
        path = next((p for p in cands if p.exists()), None)
        if path is None:
            return {"path": None, "lines": []}
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"path": _rel(path), "lines": text[-max(1, min(lines, 2000)):]}

    @app.get("/api/runs/{name:path}/report", dependencies=guarded)
    def report(name: str) -> FileResponse:
        d = run_dir(name)
        if not (d / "report.html").exists():
            raise HTTPException(404, "Todavía no hay reporte")
        return FileResponse(d / "report.html", media_type="text/html")

    @app.get("/api/grids/{name}/report", dependencies=guarded)
    def grid_report(name: str) -> FileResponse:
        if not NAME.match(name) or not (runs_dir / name / "grid_report.html").exists():
            raise HTTPException(404, "No hay reporte de esa grilla")
        return FileResponse(runs_dir / name / "grid_report.html", media_type="text/html")

    @app.get("/api/runs/{name:path}/download", dependencies=guarded)
    def download(name: str) -> StreamingResponse:
        d = run_dir(name)
        filename = name.replace("/", "__") + ".json"
        return StreamingResponse(_export(d, name), media_type="application/json",
                                 headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/runs/{name:path}", dependencies=guarded)
    def run(name: str) -> dict:
        return detail(name)

    @app.get("/api/gpu", dependencies=guarded)
    def gpu() -> dict:
        return {"gpus": gpu_status()}

    @app.get("/api/config", dependencies=guarded)
    def config() -> dict:
        defaults = base.to_dict()
        return {"defaults": defaults, "locked": sorted(LOCKED),
                "editable": [k for k in defaults if k not in LOCKED]}

    @app.get("/api/stream", dependencies=guarded)
    async def stream(request: Request, run: str | None = None, every: float = 2.0) -> StreamingResponse:
        """SSE: `runs` (todas, con su progreso) cada `every` s y `run` (detalle con pasos y evals de
        la corrida elegida) cuando cambia algún archivo suyo."""
        if run:
            run_dir(run)  # 400/404 antes de abrir el stream

        async def events():
            last_runs, last_mtime = None, None
            while not await request.is_disconnected():
                payload = json.dumps(list_runs(), ensure_ascii=False, default=str)
                if payload != last_runs:
                    last_runs = payload
                    yield f"event: runs\ndata: {payload}\n\n"
                if run:
                    m = _mtime(run_dir(run))
                    if m != last_mtime:
                        last_mtime = m
                        yield f"event: run\ndata: {json.dumps(detail(run), ensure_ascii=False, default=str)}\n\n"
                yield ": ping\n\n"
                await asyncio.sleep(max(0.5, every))

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # -- lanzar ----------------------------------------------------------------------------
    def check_overrides(overrides: dict) -> list[str]:
        locked = sorted(set(overrides) & LOCKED)
        if locked:
            raise HTTPException(400, f"No se pueden cambiar desde el monitor: {locked}")
        return [f"{k}={_yaml_value(v)}" for k, v in overrides.items()]

    def validate(sets: list[str]) -> Config:
        try:
            return load_config(config_path, sets)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/runs", dependencies=guarded)
    def launch_run(body: LaunchRun) -> dict:
        if not NAME.match(body.run_name):
            raise HTTPException(400, "run_name: letras, números, punto, guion y guion bajo (hasta 80)")
        if (runs_dir / body.run_name).exists():
            raise HTTPException(409, f"Ya existe la corrida {body.run_name}")
        sets = check_overrides(body.overrides) + [f"run_name={body.run_name}"]
        validate(sets)
        cmd = [sys.executable, str(EXPERIMENT_DIR / "step_03_train.py")]
        if config_path:
            cmd += ["--config", str(config_path)]
        cmd += [a for s in sets for a in ("--set", s)]
        log_path = logs_dir / f"{body.run_name}.log"
        pid = launcher(cmd, log_path)
        return {"name": body.run_name, "pid": pid, "log": _rel(log_path), "sets": sets}

    @app.post("/api/grids", dependencies=guarded)
    def launch_grid(body: LaunchGrid) -> dict:
        if not NAME.match(body.name):
            raise HTTPException(400, "name: letras, números, punto, guion y guion bajo (hasta 80)")
        if (runs_dir / body.name).exists():
            raise HTTPException(409, f"Ya existe {body.name}")
        check_overrides(body.common)
        check_overrides(body.grid)
        spec_data = {"name": body.name, "parallel": body.parallel, "stagger_seconds": body.stagger_seconds,
                     "common": body.common, "grid": body.grid}
        grids_dir.mkdir(parents=True, exist_ok=True)
        path = grids_dir / f"{body.name}.yaml"
        path.write_text(yaml.safe_dump(spec_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        try:
            spec = load_grid(path)
            items = plan(spec, body.name)
        except (ValueError, TypeError) as e:
            path.unlink(missing_ok=True)
            raise HTTPException(400, str(e)) from None
        for it in items:
            try:
                load_config(config_path, it["overrides"])
            except (ValueError, TypeError) as e:
                path.unlink(missing_ok=True)
                raise HTTPException(400, f"{it['label']}: {e}") from None
        cmd = [sys.executable, str(EXPERIMENT_DIR / "step_05_grid.py"), "--grid", str(path)]
        if config_path:
            cmd += ["--config", str(config_path)]
        log_path = logs_dir / f"{body.name}.log"
        pid = launcher(cmd, log_path)
        return {"name": body.name, "pid": pid, "runs": [it["label"] for it in items],
                "log": _rel(log_path)}

    return app


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _mtime(d: Path) -> float:
    try:
        return max([d.stat().st_mtime] + [p.stat().st_mtime for p in d.iterdir() if p.is_file()])
    except OSError:
        return 0.0


def _export(d: Path, name: str):
    """JSON con todo lo de la corrida, en pedazos (los gradings pueden pesar decenas de MB)."""
    dumps = lambda x: json.dumps(x, ensure_ascii=False, default=str)  # noqa: E731
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    steps, evals = glog.read_jsonl(d / "steps.jsonl"), glog.read_jsonl(d / "evals.jsonl")
    sandbox = {}
    for p in sorted(d.glob("sandbox_step_*.jsonl")):
        sandbox[str(int(p.stem.rsplit("_", 1)[1]))] = glog.read_jsonl(p)
    meta = {"run": name, "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "experiment": "exp_01_rag_sdft", "git_commit": _git_commit(),
            "files": sorted(p.name for p in d.iterdir()),
            "fields": {
                "steps": "una fila por paso de entrenamiento: loss, loss_parts (aporte forward/reverse), kl_mean, "
                         "rkl_mean y sus versiones por segmento",
                "evals": "una fila por evaluación: ejercicios apartados (KL, sintaxis, herramienta) y sandbox",
                "sandbox": "casos del sandbox por paso de evaluación, con todas las salidas crudas del modelo",
                "gradings_train / gradings_eval": "cada texto generado por el student con su prompt, la demo, "
                                                  "y por token: logprobs, top-k de student y teacher, KL forward, "
                                                  "KL reverse, pérdida y segmento"}}
    yield "{" + f'"metadata": {dumps(meta)}, "config": {dumps(cfg)}, "progress": {dumps(run_status(d))}, '
    yield f'"steps": {dumps(steps)}, "evals": {dumps(evals)}, "sandbox": {dumps(sandbox)}'
    counts = {}
    for key, fname in (("gradings_train", "gradings_train.jsonl.gz"), ("gradings_eval", "gradings_eval.jsonl.gz")):
        yield f', "{key}": ['
        n = 0
        for rec in glog.read_gz(d / fname):
            yield ("," if n else "") + dumps(rec)
            n += 1
        yield "]"
        counts[key] = n
    counts["sandbox_outputs"] = sum(len(t.get("raw_outputs", [])) for rows in sandbox.values()
                                    for r in rows for t in r.get("turns", []))
    counts.update(steps=len(steps), evals=len(evals))
    yield f', "counts": {dumps(counts)}' + "}"


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def new_token() -> str:
    return os.environ.get("PACERON_MONITOR_TOKEN") or secrets.token_urlsafe(24)


def started_banner(host: str, port: int, token: str) -> str:
    return (f"Monitor en http://{host}:{port} · {time.strftime('%H:%M:%S')}\n"
            f"Token: {token}\n"
            f"Desde la PC: ssh -N -L {port}:127.0.0.1:{port} root@<IP> -p <PUERTO> -i <clave> "
            f"y abrí apps/training-monitor/index.html")
