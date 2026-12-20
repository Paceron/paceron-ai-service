"""Grid search: arma las combinaciones, lanza cada una como un proceso de step_03_train.py (de a
`parallel` a la vez en la misma GPU) y junta los resultados en una tabla.

Cada corrida es un proceso aparte con su propio modelo cargado: no comparten nada en memoria, así que
una que falla no tumba a las demás, y una grilla cortada se retoma con --resume.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from . import grading_log as glog

SHORT = {"ema_decay": "ema", "learning_rate": "lr", "steps": "s", "lora_r": "r", "queries_per_batch": "q"}


@dataclass
class GridSpec:
    name: str = "auto"
    parallel: int = 1
    stagger_seconds: float = 60.0
    common: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)


def load_grid(path: str | Path) -> GridSpec:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(data) - {"name", "parallel", "stagger_seconds", "common", "grid"}
    if unknown:
        raise ValueError(f"Claves desconocidas en la grilla: {sorted(unknown)}")
    spec = GridSpec(**data)
    if not spec.grid or any(not isinstance(v, list) or not v for v in spec.grid.values()):
        raise ValueError("`grid` tiene que tener al menos una clave, cada una con una lista no vacía")
    clash = set(spec.grid) & set(spec.common)
    if clash:
        raise ValueError(f"Claves en `grid` y en `common` a la vez: {sorted(clash)}")
    if int(spec.parallel) < 1:
        raise ValueError("parallel tiene que ser 1 o más")
    return spec


def combinations(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def label(combo: dict) -> str:
    return "-".join(f"{SHORT.get(k, k)}{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else f"{SHORT.get(k, k)}{v}" for k, v in combo.items())


def grid_name(spec: GridSpec) -> str:
    return spec.name if spec.name != "auto" else "grid-" + datetime.now().strftime("%Y%m%d-%H%M%S")


def _yaml_value(v) -> str:
    """Valor para `--set clave=valor` que YAML vuelve a leer con el mismo tipo. Ojo: PyYAML lee
    `1e-05` como texto; safe_dump lo escribe `1.0e-05`, que sí es un float."""
    return yaml.safe_dump(v, default_flow_style=True).split("\n", 1)[0]


def plan(spec: GridSpec, name: str) -> list[dict]:
    """Una entrada por combinación. Solo la primera evalúa el paso 0 (modelo base, igual en todas)."""
    items = []
    for i, combo in enumerate(combinations(spec.grid)):
        lab = label(combo)
        sets = {**spec.common, **combo, "run_name": f"{name}/{lab}", "eval_at_start": i == 0}
        items.append({"label": lab, "combo": combo, "overrides": [f"{k}={_yaml_value(v)}" for k, v in sets.items()]})
    if len({it["label"] for it in items}) != len(items):
        raise ValueError("Dos combinaciones dan la misma etiqueta")
    return items


def is_done(run_dir: Path) -> bool:
    return (run_dir / "adapter").is_dir()


def set_aside_incomplete(run_dir: Path) -> Path | None:
    """Una corrida cortada a la mitad se renombra (no se borra) para poder relanzarla con el mismo nombre."""
    if not run_dir.exists() or is_done(run_dir):
        return None
    target = run_dir.with_name(f"{run_dir.name}.incompleta-{datetime.now():%Y%m%d-%H%M%S}")
    run_dir.rename(target)
    return target


def launch(jobs: list[dict], parallel: int, log_dir: Path, on_finish=None, poll_seconds: float = 5.0,
           stagger_seconds: float = 0.0, on_tick=None, tick_seconds: float = 60.0, should_stop=None) -> list[dict]:
    """Corre `jobs` ({label, cmd}) de a `parallel` procesos. Cada uno escribe su consola en log_dir/<label>.log.

    Cada proceso va a su ritmo (uno puede estar evaluando mientras otro entrena): apenas termina uno,
    arranca el siguiente. `stagger_seconds` separa los arranques para que no carguen el modelo todos a
    la vez (es cuando más RAM usan).

    Si `should_stop()` da True (la grilla se canceló): no arranca ninguna más y les manda SIGTERM a las
    que están corriendo, que cortan en un punto seguro y guardan lo hecho (ver trainer.py)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
           "PYTHONIOENCODING": "utf-8"}
    pending, running, results = list(jobs), [], []
    last_start, last_tick = float("-inf"), time.time()
    stopping = False
    while pending or running:
        if not stopping and should_stop and should_stop():
            stopping = True
            if pending:
                print(f"■ Grilla cancelada: no se lanzan {', '.join(j['label'] for j in pending)}", flush=True)
            pending.clear()
            for job, proc, _, _ in running:
                print(f"■ cancelando {job['label']} (pid {proc.pid})", flush=True)
                proc.terminate()
        if on_tick and time.time() - last_tick >= tick_seconds:
            last_tick = time.time()
            on_tick()
        while pending and len(running) < parallel and time.time() - last_start >= stagger_seconds:
            job = pending.pop(0)
            log = open(log_dir / f"{job['label']}.log", "w", encoding="utf-8")  # noqa: SIM115 - se cierra al terminar
            proc = subprocess.Popen(job["cmd"], stdout=log, stderr=subprocess.STDOUT, env=env)
            last_start = time.time()
            running.append((job, proc, log, last_start))
            print(f"▶ {job['label']} (pid {proc.pid})", flush=True)
        time.sleep(poll_seconds if running or pending else 0)
        for item in list(running):
            job, proc, log, t0 = item
            code = proc.poll()
            if code is None:
                continue
            log.close()
            running.remove(item)
            res = {"label": job["label"], "returncode": code, "minutes": round((time.time() - t0) / 60, 1)}
            results.append(res)
            if stopping:
                res["cancelled"] = True
            mark = "■" if stopping else "✓" if code == 0 else "✗"
            print(f"{mark} {job['label']} {'cancelada ' if stopping else ''}en {res['minutes']} min"
                  + ("" if code == 0 else f" (código {code}, ver {log_dir / (job['label'] + '.log')})"), flush=True)
            if on_finish:
                on_finish(res)
    return results


# -- resumen ------------------------------------------------------------------------------------
def _rate(sb: dict, key: str):
    v = (sb or {}).get(key)
    return round(v["ok"] / v["n"], 4) if v and v.get("n") else None


def _eval_row(e: dict) -> dict:
    ex, sb = e.get("exercises") or {}, e.get("sandbox") or {}
    return {
        "step": e.get("step"),
        "eval_kl": ex.get("kl_mean"), "eval_rkl": ex.get("rkl_mean"), "eval_loss": ex.get("loss"),
        "drift_kl": ex.get("drift_kl"),
        "ex_syntax": ex.get("syntax_ok"), "ex_tool": ex.get("tool_match"),
        "sb_success": _rate(sb, "success"), "sb_retrieval3": _rate(sb, "retrieval_hit_within_3"),
        "sb_retrieval1": _rate(sb, "retrieval_hit_first"), "sb_tool": _rate(sb, "tool_ok"),
        "sb_close_chat": _rate(sb, "close_chat_ok"), "sb_syntax": _rate(sb, "syntax_ok"),
        "sb_syntax_lenient": _rate(sb, "syntax_lenient_ok"),
    }


def summarize(grid_dir: Path) -> dict:
    """Lee cada corrida de la grilla y arma filas comparables (última evaluación de cada una)."""
    grid_dir = Path(grid_dir)
    meta = json.loads((grid_dir / "grid.json").read_text(encoding="utf-8")) if (grid_dir / "grid.json").exists() else {}
    keys = list((meta.get("grid") or {}).keys())
    runs, baseline = [], None
    for cfg_path in sorted(grid_dir.glob("*/config.json")):
        run_dir = cfg_path.parent
        if ".incompleta-" in run_dir.name:
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        evals = glog.read_jsonl(run_dir / "evals.jsonl")
        steps = glog.read_jsonl(run_dir / "steps.jsonl")
        for e in evals:
            if e.get("step") == 0 and baseline is None:
                baseline = _eval_row(e)
        trained = [e for e in evals if e.get("step", 0) > 0]
        runs.append({
            "label": run_dir.name,
            "params": {k: cfg.get(k) for k in keys} if keys else {},
            "status": "terminada" if is_done(run_dir) else "en curso o cortada",
            "steps_done": steps[-1]["step"] if steps else 0, "steps_total": cfg.get("steps"),
            "train_kl_last": steps[-1].get("kl_mean") if steps else None,
            "seconds_per_step": round(sum(s.get("seconds", 0) for s in steps) / len(steps), 1) if steps else None,
            "vram_max_gb": max((s.get("vram_max_gb") or 0 for s in steps), default=None) or None,
            "final": _eval_row(trained[-1]) if trained else None,
            "evals": [_eval_row(e) for e in trained],
            "train": [{"step": s["step"], "kl": s.get("kl_mean")} for s in steps],
        })
    return {"name": grid_dir.name, "grid": meta.get("grid", {}), "common": meta.get("common", {}),
            "baseline": baseline, "runs": runs}
