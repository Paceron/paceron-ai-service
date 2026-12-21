"""API del monitor de entrenamiento: corre en el pod y la consulta la página local
(apps/training-monitor/) a través de un túnel SSH.

- Escucha en 127.0.0.1 (step_07_monitor.py): desde afuera solo se llega con el túnel.
- Todo, menos /api/health, pide `Authorization: Bearer <token>`. El token lo genera step_07 al
  arrancar (o sale de PACERON_MONITOR_TOKEN); no se guarda en ningún archivo.
- Lanzar corridas: solo step_03_train.py y step_05_grid.py, con hiperparámetros que valida el mismo
  load_config que usa el entrenamiento. Las claves con rutas (datos, salidas) no se pueden cambiar.
- Sandbox de prompts (/api/playground/*): generar con Qwen sobre un dato de prueba editado, con top-k por
  token. Un solo backbone en memoria (ver playground.py); durante un entrenamiento, una segunda copia
  solo si se pide (`force`) y entra en la VRAM libre.
- Explorador de tokens: se arma en el momento con lo que haya (no hace falta esperar a report_every).
- Cancelar una corrida: SIGTERM a su proceso; corta en un punto seguro y guarda todo (ver trainer.py).
- Grillas: cancelar = SIGTERM al lanzador (step_05_grid.py), que no lanza más y cancela las que corren;
  retomar = step_05_grid.py --resume (rehace solo las que no terminaron).
- Una GPU, un entrenamiento: no se lanza nada si ya hay uno corriendo, salvo que se pida `force`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import grading_log as glog
from . import playground as pg
from .config import EXPERIMENT_DIR, REPO_ROOT, Config, load_config
from .grid import _yaml_value, is_done, load_grid, plan
from .progress import FINAL_PHASES, pid_alive, run_status
from .progress import read as read_progress
from .report import build_report

NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,79}$")  # sin "." al principio: nada de ".."
# Rutas y nombres: no se tocan desde la página (no tiene sentido y abre la puerta a escribir donde no va).
LOCKED = {"run_name", "dataset", "questions", "scenarios", "output_dir", "index_cache"}
SUMMARY_KEYS = ("steps", "lora_r", "ema_decay", "learning_rate", "loss", "loss_mix", "queries_per_batch",
                "warmup_steps", "eval_every", "seed")


class LaunchRun(BaseModel):
    run_name: str
    overrides: dict = Field(default_factory=dict)
    force: bool = False  # lanzar aunque haya otro entrenamiento en la GPU


class Generate(BaseModel):
    messages: list[dict]
    adapter: str | None = None          # None = Qwen base; si no, "<corrida>/adapter" o ".../adapter_step_0008"
    max_new_tokens: int | None = None   # None = el mismo tope que el agente
    temperature: float = 0.0            # 0 = greedy, como el agente
    top_p: float = 1.0
    seed: int = 0
    top_k: int = 10                     # cuántas alternativas mostrar por token
    repetition_penalty: float | None = None  # None = 1.0 (sin penalización, como el entrenamiento y el agente)
    sample_top_k: int | None = None     # top_k del muestreo (solo con temperatura > 0); None = 0 (sin top_k)
    guardrails: bool = False            # los del motor en producción (paceron_common.guardrails)


class LoadModel(BaseModel):
    force: bool = False  # cargar aunque haya un entrenamiento (segunda copia del backbone)


class LaunchGrid(BaseModel):
    name: str
    parallel: int = 1
    stagger_seconds: float = 60.0
    common: dict = Field(default_factory=dict)
    grid: dict
    force: bool = False


class ResumeGrid(BaseModel):
    force: bool = False


def popen_launcher(cmd: list[str], log_path: Path) -> int:
    """Proceso aparte, en su propia sesión: sigue aunque la API se caiga o se reinicie."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    return proc.pid


def terminate(pid: int) -> None:
    """SIGTERM a una corrida o a una grilla, solo si ese pid sigue siendo step_03_train.py o
    step_05_grid.py (no otro proceso que reusó el pid)."""
    cmdline = Path(f"/proc/{pid}/cmdline")
    if cmdline.exists() and not any(x in cmdline.read_bytes() for x in (b"step_03_train", b"step_05_grid")):
        raise ProcessLookupError(pid)
    os.kill(pid, signal.SIGTERM)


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


def create_app(token: str, config_path: str | Path | None = None, launcher=popen_launcher,
               engine: pg.Engine | None = None, killer=terminate) -> FastAPI:
    base = load_config(config_path)
    engine = engine or pg.Engine(base)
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
                "config": {k: cfg.get(k) for k in SUMMARY_KEYS},
                "has_report": (d / "report.html").exists() or bool(_report_inputs(d)), "mtime": _mtime(d)}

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
                pid = meta.get("launcher_pid")
                items.append({"kind": "grid", "name": d.name, "grid": meta.get("grid"), "common": meta.get("common"),
                              "parallel": meta.get("parallel"), "runs": children, "mtime": _mtime(d),
                              "has_report": (d / "grid_report.html").exists(),
                              "launcher_alive": isinstance(pid, int) and pid_alive(pid),
                              "pending": sum(not is_done(d / r["label"]) for r in meta.get("runs", []))})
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
        """El entrenamiento lo rearma cada report_every pasos; si hay datos más nuevos, se rearma acá."""
        d = run_dir(name)
        inputs = _report_inputs(d)
        out = d / "report.html"
        if inputs and (not out.exists() or max(p.stat().st_mtime for p in inputs) > out.stat().st_mtime):
            build_report(d)
        if not out.exists():
            raise HTTPException(404, "Todavía no hay datos para el explorador")
        return FileResponse(out, media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.post("/api/runs/{name:path}/cancel", dependencies=guarded)
    def cancel_run(name: str) -> dict:
        d = run_dir(name)
        s = read_progress(d)
        if not s or run_status(d)["phase"] in FINAL_PHASES:
            raise HTTPException(409, "La corrida no está corriendo")
        pid = s.get("pid")
        if not isinstance(pid, int) or not _alive(pid):
            raise HTTPException(409, "El proceso de esa corrida ya no existe")
        try:
            killer(pid)
        except (ProcessLookupError, PermissionError):
            raise HTTPException(409, "El proceso de esa corrida ya no existe") from None
        return {"name": name, "pid": pid, "detail": "Cancelación pedida: corta antes del próximo ejercicio y guarda lo hecho."}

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
        ensure_gpu_free(body.force)
        cmd = [sys.executable, str(EXPERIMENT_DIR / "step_03_train.py")]
        if config_path:
            cmd += ["--config", str(config_path)]
        cmd += [a for s in sets for a in ("--set", s)]
        log_path = logs_dir / f"{body.run_name}.log"
        freed = free_playground()
        pid = launcher(cmd, log_path)
        return {"name": body.run_name, "pid": pid, "log": _rel(log_path), "sets": sets, "playground_freed": freed}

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
        try:
            ensure_gpu_free(body.force)
        except HTTPException:
            path.unlink(missing_ok=True)
            raise
        cmd = [sys.executable, str(EXPERIMENT_DIR / "step_05_grid.py"), "--grid", str(path)]
        if config_path:
            cmd += ["--config", str(config_path)]
        log_path = logs_dir / f"{body.name}.log"
        freed = free_playground()
        pid = launcher(cmd, log_path)
        return {"name": body.name, "pid": pid, "runs": [it["label"] for it in items],
                "log": _rel(log_path), "playground_freed": freed}

    def grid_meta(name: str) -> tuple[Path, dict]:
        if not NAME.match(name) or not (runs_dir / name / "grid.json").exists():
            raise HTTPException(404, f"No existe la grilla {name}")
        d = runs_dir / name
        return d, json.loads((d / "grid.json").read_text(encoding="utf-8"))

    def launcher_alive(meta: dict) -> bool:
        pid = meta.get("launcher_pid")
        return isinstance(pid, int) and pid_alive(pid)

    @app.post("/api/grids/{name}/cancel", dependencies=guarded)
    def cancel_grid(name: str) -> dict:
        _, meta = grid_meta(name)
        if not launcher_alive(meta):
            raise HTTPException(409, "La grilla no está corriendo")
        try:
            killer(meta["launcher_pid"])
        except (ProcessLookupError, PermissionError):
            raise HTTPException(409, "El lanzador de esa grilla ya no existe") from None
        return {"name": name, "pid": meta["launcher_pid"],
                "detail": "Cancelación pedida: no se lanzan más y las que corren cortan antes del próximo ejercicio."}

    @app.post("/api/grids/{name}/resume", dependencies=guarded)
    def resume_grid(name: str, body: ResumeGrid) -> dict:
        d, meta = grid_meta(name)
        if launcher_alive(meta):
            raise HTTPException(409, "La grilla sigue corriendo")
        pending = [r["label"] for r in meta.get("runs", []) if not is_done(d / r["label"])]
        if not pending:
            raise HTTPException(409, "No queda nada por correr: están todas terminadas")
        ensure_gpu_free(body.force)
        path = grids_dir / f"{name}.yaml"
        if not path.exists():  # lanzada desde la consola con otro yaml: se rearma con lo que guardó grid.json
            grids_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump({"name": name, "parallel": meta.get("parallel", 1),
                                            "common": meta.get("common") or {}, "grid": meta.get("grid") or {}},
                                           allow_unicode=True, sort_keys=False), encoding="utf-8")
        cmd = [sys.executable, str(EXPERIMENT_DIR / "step_05_grid.py"), "--grid", str(path), "--resume", name]
        if config_path:
            cmd += ["--config", str(config_path)]
        cmd += [a for o in meta.get("overrides") or [] for a in ("--set", o)]
        log_path = logs_dir / f"{name}.log"
        freed = free_playground()
        pid = launcher(cmd, log_path)
        return {"name": name, "pid": pid, "pending": pending, "log": _rel(log_path), "playground_freed": freed}

    def ensure_gpu_free(force: bool) -> None:
        busy = active_trainings()
        if busy and not force:
            raise HTTPException(409, f"Ya hay un entrenamiento en la GPU: {', '.join(busy)}. "
                                     "Lanzar otro a la vez puede quedarse sin VRAM.")

    # -- sandbox de prompts ------------------------------------------------------------------
    # Un solo backbone por proceso (ver playground.py). Si hay un entrenamiento corriendo, ese proceso
    # ya tiene el suyo: el sandbox no carga otro. Antes de lanzar, se libera el del sandbox.
    def free_playground() -> bool:
        try:
            return engine.unload()
        except pg.Busy as e:
            raise HTTPException(409, f"{e}: el sandbox tiene el modelo ocupado") from None

    def active_trainings() -> list[str]:
        out = []
        for it in list_runs():
            for r in it.get("runs", [it]) if it["kind"] == "grid" else [it]:
                s = r.get("status")
                if s and s.get("phase") not in FINAL_PHASES and time.time() - s.get("updated_at", 0) < 900:
                    if _alive(s.get("pid")):
                        out.append(r["name"])
        return out

    items_cache: dict = {}

    def items() -> list[dict]:
        if "all" not in items_cache:
            from .run import current_system, data_dir

            try:
                system = current_system(base)
            except Exception:  # noqa: BLE001 — sin corpus quedan los system prompts guardados
                system = None
            items_cache["all"] = pg.load_items(data_dir(base), system)
        return items_cache["all"]

    def adapter_ref(name: str | None) -> tuple[str, Path] | None:
        if name is None:
            return None
        parts = name.split("/")
        if not 2 <= len(parts) <= 3 or not all(NAME.match(p) for p in parts) or not pg.ADAPTER_DIR.match(parts[-1]):
            raise HTTPException(400, "Adapter inválido")
        d = runs_dir.joinpath(*parts)
        if not (d / "adapter_config.json").exists():
            raise HTTPException(404, f"No existe el adapter {name}")
        return name, d

    @app.get("/api/playground/items", dependencies=guarded)
    def playground_items(reload: bool = False) -> list[dict]:
        if reload:
            items_cache.clear()
        return [pg.summary(it) for it in items()]

    @app.get("/api/playground/items/{item_id:path}", dependencies=guarded)
    def playground_item(item_id: str) -> dict:
        for it in items():
            if it["id"] == item_id:
                return it
        raise HTTPException(404, f"No existe {item_id}")

    @app.get("/api/playground/status", dependencies=guarded)
    def playground_status() -> dict:
        gpus = gpu_status()
        return {**engine.status(), "trainings": active_trainings(),
                "vram_needed_mb": pg.vram_needed_mb(base),
                "vram_free_mb": gpus[0]["mem_total_mb"] - gpus[0]["mem_used_mb"] if gpus else None,
                "adapters": pg.available_adapters(runs_dir, base.model_name),
                "defaults": {"max_new_tokens": base.max_new_tokens, "temperature": 0.0, "top_p": 1.0,
                             "seed": 0, "top_k": 10}}

    @app.post("/api/playground/load", dependencies=guarded)
    def playground_load(body: LoadModel | None = None) -> dict:
        busy = active_trainings()
        if busy and engine.backend is None:
            # El entrenamiento es otro proceso: su copia en la GPU no se puede compartir. Una segunda copia
            # solo si se pide y entra en la VRAM libre (si no, se quedaría sin memoria el entrenamiento).
            need = pg.vram_needed_mb(base)
            if not (body and body.force):
                raise HTTPException(409, f"Hay un entrenamiento corriendo ({', '.join(busy)}) con su propia copia "
                                         f"del modelo. Para usar el sandbox igual hay que cargar otra (~{need / 1024:.1f} GB "
                                         "de VRAM) y comparten la GPU.")
            gpus = gpu_status()
            free = gpus[0]["mem_total_mb"] - gpus[0]["mem_used_mb"] if gpus else None
            if free is not None and free < need:
                raise HTTPException(409, f"No entra otra copia: hacen falta ~{need / 1024:.1f} GB de VRAM y hay "
                                         f"{free / 1024:.1f} GB libres. Esperá a que termine el entrenamiento.")
        engine.load()
        return engine.status()

    @app.post("/api/playground/unload", dependencies=guarded)
    def playground_unload() -> dict:
        return {"freed": free_playground(), **engine.status()}

    @app.post("/api/playground/generate", dependencies=guarded)
    def playground_generate(body: Generate) -> dict:
        try:
            messages = pg.validate_messages(body.messages)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        max_new = body.max_new_tokens or base.max_new_tokens
        if not 1 <= max_new <= 8192 or not 1 <= body.top_k <= 20 or not 0 <= body.temperature <= 2 \
                or not 0 < body.top_p <= 1 or (body.repetition_penalty is not None and not 0.5 <= body.repetition_penalty <= 2) \
                or (body.sample_top_k is not None and not 0 <= body.sample_top_k <= 1000):
            raise HTTPException(400, "max_new_tokens 1–8192, top_k 1–20, temperature 0–2, top_p (0, 1], "
                                     "repetition_penalty 0.5–2, sample_top_k 0–1000")
        try:
            out = engine.generate(messages, adapter_ref(body.adapter), max_new_tokens=max_new,
                                  temperature=body.temperature, top_p=body.top_p, seed=body.seed, top_k=body.top_k,
                                  repetition_penalty=body.repetition_penalty, sample_top_k=body.sample_top_k,
                                  guardrails=body.guardrails)
        except pg.Busy as e:
            raise HTTPException(409, str(e)) from None
        return {**out, "adapter": body.adapter, "max_new_tokens": max_new, "temperature": body.temperature,
                "top_p": body.top_p, "seed": body.seed, "guardrails": body.guardrails}

    # La página del monitor, desde el mismo origen: sirve para abrirla desde el celular con una sola
    # dirección (túnel o red local). La página no tiene nada secreto; la API sigue pidiendo el token.
    page = REPO_ROOT / "apps" / "training-monitor"
    if page.is_dir():
        app.mount("/", StaticFiles(directory=page, html=True), name="monitor")
    return app


def _alive(pid) -> bool:
    return pid_alive(pid)


def _report_inputs(d: Path) -> list[Path]:
    """Lo que alimenta al explorador de tokens (si no hay nada, no hay qué mostrar)."""
    names = ("steps.jsonl", "evals.jsonl", "gradings_eval.jsonl.gz", "gradings_train.jsonl.gz")
    return [d / n for n in names if (d / n).exists()]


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
