"""Progreso de una corrida: barra en la consola y `progress.json` en la carpeta de la corrida.

El entrenador avisa cada paso y cada caso de evaluación. Con eso se estima cuánto falta:
pasos que quedan × segundos por paso + evaluaciones que quedan × segundos por evaluación (medidos
en esta misma corrida). `step_06_progress.py` lee los progress.json y dibuja una barra por corrida,
así se puede mirar una corrida sola o toda una grilla en paralelo.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


# La corrida ya no avanza. "falló": cortó con un error (queda en detail). "interrumpida": el proceso
# murió sin avisar (kill -9, se apagó el pod); no la escribe nadie, la deduce run_status.
FINAL_PHASES = ("terminada", "cancelada", "falló", "interrumpida")
STOPPED_PHASES = ("cancelada", "falló", "interrumpida")  # cortadas antes de terminar


def pid_alive(pid) -> bool:
    """En Linux (el pod) se mira /proc; en otros sistemas, o sin pid, se asume que sigue viva."""
    if not isinstance(pid, int) or os.name != "posix" or not Path("/proc").exists():
        return True
    return Path(f"/proc/{pid}").exists()


def bar(fraction: float | None, width: int = 24) -> str:
    if fraction is None:
        return "░" * width
    full = round(max(0.0, min(1.0, fraction)) * width)
    return "█" * full + "░" * (width - full)


def fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def planned_evals(steps: int, eval_every: int, eval_at_start: bool) -> list[int]:
    """En qué pasos evalúa el entrenador (mismo criterio que SDFTTrainer.train)."""
    mid = [k for k in range(1, steps) if eval_every and k % eval_every == 0]
    return ([0] if eval_at_start else []) + mid + [steps]


class Progress:
    def __init__(self, run_dir: Path, steps: int, eval_every: int, eval_at_start: bool, echo: bool = True):
        self.path = Path(run_dir) / "progress.json"
        self.label = Path(run_dir).name
        self.steps = steps
        self.evals = planned_evals(steps, eval_every, eval_at_start)
        self.echo = echo
        self.t0 = time.time()
        self.step = 0
        self.step_seconds: list[float] = []
        self.eval_seconds: list[float] = []
        self.evals_done = 0
        self.phase = "arrancando"
        self.detail = ""
        self._eval_t0 = None
        self._eval_items = (0, 0)  # (hechos, total) de la evaluación en curso
        self.write()

    # -- avisos del entrenador ---------------------------------------------------------------
    def set_phase(self, phase: str, detail: str = "") -> None:
        self.phase, self.detail = phase, detail
        self.write(echo=True)

    def step_detail(self, detail: str) -> None:
        """Dentro de un paso (generando, puntuando k/n): solo el archivo, la consola ya tiene la línea del paso."""
        self.phase, self.detail = "entrenando", f"paso {self.step + 1}/{self.steps}: {detail}"
        self.write()

    def eval_start(self, step: int, total_items: int) -> None:
        self.phase, self._eval_t0, self._eval_items = "evaluando", time.time(), (0, total_items)
        self.detail = f"evaluación del paso {step}"
        self.write()

    def eval_tick(self, part: str, i: int, n: int) -> None:
        done_before = self._eval_items[0]
        self._eval_items = (done_before + 1, self._eval_items[1])
        self.detail = f"evaluación del paso {self.step}: {part} {i}/{n}"
        self.write(echo=True)

    def eval_end(self) -> None:
        if self._eval_t0 is not None:
            self.eval_seconds.append(time.time() - self._eval_t0)
        self.evals_done += 1
        self._eval_t0 = None
        self.phase, self.detail = "entrenando", ""
        self.write()

    def step_done(self, step: int, seconds: float) -> None:
        self.step = step
        self.step_seconds.append(seconds)
        self.phase, self.detail = "entrenando", f"paso {step}/{self.steps}"
        self.write(echo=True)

    def finish(self) -> None:
        self.phase, self.detail = "terminada", ""
        self.write(echo=True)

    def cancel(self) -> None:
        self._eval_t0 = None
        self.phase, self.detail = "cancelada", f"cancelada en el paso {self.step}/{self.steps}"
        self.write(echo=True)

    def fail(self, error: str) -> None:
        self._eval_t0 = None
        self.phase, self.detail = "falló", f"falló en el paso {self.step}/{self.steps}: {error}"
        self.write(echo=True)

    # -- estimación ---------------------------------------------------------------------------
    def eta(self) -> float | None:
        if self.phase in FINAL_PHASES:
            return 0.0
        per_step = sum(self.step_seconds) / len(self.step_seconds) if self.step_seconds else None
        per_eval = sum(self.eval_seconds) / len(self.eval_seconds) if self.eval_seconds else None
        current_left = 0.0
        if self._eval_t0 is not None:
            done, total = self._eval_items
            spent = time.time() - self._eval_t0
            if per_eval is None and done:
                per_eval = spent / done * total
            if per_eval is None:
                return None
            current_left = max(per_eval - spent, 0.0)
        evals_left = len(self.evals) - self.evals_done - (1 if self._eval_t0 is not None else 0)
        steps_left = self.steps - self.step
        if (steps_left and per_step is None) or (evals_left and per_eval is None):
            return None
        return current_left + steps_left * (per_step or 0) + evals_left * (per_eval or 0)

    def fraction(self) -> float | None:
        if self.phase == "terminada":
            return 1.0
        if self.phase in STOPPED_PHASES:
            return self.step / self.steps if self.steps else 0.0
        eta = self.eta()
        elapsed = time.time() - self.t0
        return None if eta is None else elapsed / (elapsed + eta)

    def snapshot(self) -> dict:
        eta = self.eta()
        return {
            "label": self.label, "phase": self.phase, "detail": self.detail,
            "step": self.step, "steps": self.steps,
            "evals_done": self.evals_done, "evals_total": len(self.evals),
            "elapsed_s": round(time.time() - self.t0, 1), "eta_s": None if eta is None else round(eta, 1),
            "fraction": self.fraction(),
            "sec_per_step": round(sum(self.step_seconds) / len(self.step_seconds), 1) if self.step_seconds else None,
            "sec_per_eval": round(sum(self.eval_seconds) / len(self.eval_seconds), 1) if self.eval_seconds else None,
            "updated_at": time.time(), "pid": os.getpid(),
        }

    def line(self, snap: dict | None = None) -> str:
        return render_line(snap or self.snapshot())

    def write(self, echo: bool = False) -> None:
        snap = self.snapshot()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)  # atómico: quien lee nunca ve un archivo a medias
        if echo and self.echo:
            print(render_line(snap), flush=True)


def render_line(s: dict, label_width: int = 0) -> str:
    frac = s.get("fraction")
    pct = "  ?%" if frac is None else f"{round(100 * frac):>3}%"
    label = f"{s['label']:<{label_width}} " if label_width else ""
    what = s.get("detail") or s.get("phase", "")
    phase = s.get("phase")
    eta = "listo" if phase == "terminada" else phase if phase in FINAL_PHASES else f"faltan ~{fmt_time(s.get('eta_s'))}"
    speed = f" · {s['sec_per_step']}s/paso" if s.get("sec_per_step") else ""
    return (f"{label}{bar(frac)} {pct} · paso {s['step']}/{s['steps']} · evals {s['evals_done']}/{s['evals_total']} · "
            f"{what} · {fmt_time(s.get('elapsed_s'))} · {eta}{speed}")


def read(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "progress.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# -- lectura desde afuera (step_06_progress.py y el lanzador de la grilla) --------------------
def run_status(run_dir: Path) -> dict:
    s = read(run_dir)
    if s:
        if s["phase"] not in FINAL_PHASES and not pid_alive(s.get("pid")):
            where = f"paso {s.get('step', 0)}/{s.get('steps', '?')}"
            s.update(phase="interrumpida", eta_s=0,
                     detail=f"el proceso terminó sin avisar en el {where} (mirá el log)",
                     fraction=s.get("step", 0) / s["steps"] if s.get("steps") else 0.0)
        elif s["phase"] not in FINAL_PHASES and time.time() - s.get("updated_at", 0) > 1800:
            s["detail"] = (s.get("detail") or s["phase"]) + " (sin novedades hace más de 30 min: ¿se cortó?)"
        return s
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    steps_path = run_dir / "steps.jsonl"
    done = sum(1 for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()) if steps_path.exists() else 0
    total = cfg.get("steps") or 0
    finished = (run_dir / "adapter").is_dir()
    return {"label": run_dir.name, "phase": "terminada" if finished else "sin progress.json", "detail": "",
            "step": done, "steps": total, "evals_done": "?", "evals_total": "?", "elapsed_s": None,
            "eta_s": 0 if finished else None, "fraction": 1.0 if finished else (done / total if total else None)}


def grid_lines(grid_dir: Path) -> list[str]:
    meta = json.loads((grid_dir / "grid.json").read_text(encoding="utf-8"))
    labels = [r["label"] for r in meta.get("runs", [])]
    width = max((len(x) for x in labels), default=10)
    statuses, lines = [], []
    for lab in labels:
        d = grid_dir / lab
        if not (d / "config.json").exists():
            statuses.append(None)
            lines.append(f"{lab:<{width}} {bar(0.0)}   0% · en cola")
            continue
        s = run_status(d)
        statuses.append(s)
        lines.append(render_line(s, width))
    fracs = [(s or {}).get("fraction") or 0.0 for s in statuses]
    done = sum(1 for s in statuses if s and s["phase"] in FINAL_PHASES)
    running = sum(1 for s in statuses if s and s["phase"] not in FINAL_PHASES)
    total = sum(fracs) / len(fracs) if fracs else 0.0
    # Lo que falta: la corrida más larga de las que corren + las de la cola, de a `parallel`.
    etas = [s["eta_s"] for s in statuses if s and s["phase"] not in FINAL_PHASES and s.get("eta_s") is not None]
    lengths = [s["elapsed_s"] + (s.get("eta_s") or 0) for s in statuses if s and s.get("elapsed_s") and s.get("eta_s") is not None]
    queued = len(labels) - done - running
    parallel = max(int(meta.get("parallel", 1)), 1)
    eta = None
    if lengths and (etas or not running):
        avg = sum(lengths) / len(lengths)
        eta = (max(etas) if etas else 0) + -(-queued // parallel) * avg
    head = (f"{'GRILLA ' + grid_dir.name:<{width}} {bar(total)} {round(100 * total):>3}% · {done} terminadas · "
            f"{running} corriendo · {queued} en cola · faltan ~{fmt_time(eta)}")
    return [head, "-" * len(head)] + lines
