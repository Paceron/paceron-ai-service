"""Entrenador SDFT on-policy (adaptado de exp-01 a ejercicios multiturno con herramientas).

Un paso:
1. Para cada ejercicio del batch, el student genera UN mensaje (thinking + tool_call) viendo solo el
   prefijo de la conversación (sampling, temperatura 0.7, top-p 0.9). Los ejercicios del paso se
   generan juntos, en tandas ordenadas por largo y con tope de memoria (`plan_chunks`).
2. Esos mismos tokens se puntúan con el student (con gradiente) y con el teacher (sin gradiente),
   que además ve la demostración de DeepSeek para ese ejercicio.
3. Pérdida por token según `loss` (por defecto la KL simétrica: mitad forward, mitad reverse),
   promediada con pesos por segmento. Se registra cuánto aporta cada término.
4. Paso del optimizador sobre las B del student, y después la EMA del teacher.

Cada grading queda registrado con el top-k de ambos modelos en cada posición (grading_log.py).
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from . import grading_log as glog
from .config import Config
from .data import encode, student_messages, teacher_messages
from .losses import forward_kl, log_probs, loss_terms, position_stats, token_weights, weighted_mean
from .model import sampling_kwargs
from .segments import segment_tokens, token_bytes, token_texts


def _vram_gb() -> float | None:
    """Pico de VRAM ocupada por tensores desde el último reset (se resetea en cada fase del paso)."""
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None


def _vram_phase_start() -> None:
    """Suelta la caché de PyTorch y arranca a medir el pico de nuevo. Sin esto, nvidia-smi muestra lo que
    PyTorch se guardó para reusar (después de un pico se queda con casi toda la GPU) y el pico del log
    es el máximo desde que arrancó el proceso, no el de este paso."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def plan_chunks(lengths: list[int], *, max_rows: int, max_tokens: int, new_tokens: int) -> list[list[int]]:
    """Agrupa prompts en tandas para generar juntos. Devuelve índices (del orden original) por tanda.

    Se ordenan de más largo a más corto: en una tanda todas las filas se rellenan hasta el prompt más
    largo, así que juntar largos con cortos desperdicia memoria en relleno. El costo de una tanda es lo
    que ocupa su caché KV al final: filas × (prompt más largo + new_tokens) ≤ max_tokens (0 = sin tope).
    Una tanda tiene al menos un prompt, aunque solo él ya pase el tope. max_rows 0 = sin tope de filas.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    chunks: list[list[int]] = []
    for i in order:
        cur = chunks[-1] if chunks else None
        if cur is not None:
            rows = len(cur) + 1
            width = lengths[cur[0]] + new_tokens  # el primero es el más largo de la tanda
            fits_rows = not max_rows or rows <= max_rows
            fits_tokens = not max_tokens or rows * width <= max_tokens
            if fits_rows and fits_tokens:
                cur.append(i)
                continue
        chunks.append([i])
    return chunks


class SDFTTrainer:
    def __init__(self, adapters, tokenizer, cfg: Config, train_set: list[dict], eval_set: list[dict],
                 cases: list[dict], run_dir: Path, report_fn=None):
        from transformers import get_linear_schedule_with_warmup

        self.a, self.tok, self.cfg = adapters, tokenizer, cfg
        self.model = adapters.model
        self.train_set, self.eval_set, self.cases = train_set, eval_set, cases
        self.run_dir = run_dir
        self.report_fn = report_fn
        self.device = cfg.device
        self.checkpointing = bool(cfg.gradient_checkpointing)  # se prende solo si falta VRAM (grade_train)
        params = adapters.trainable_parameters()
        self.optimizer = self._optimizer(params)
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, cfg.warmup_steps, max(cfg.steps, 1))
        self.text_of = glog.TokenText(tokenizer)
        from .model import stop_token_ids

        self.stop_ids = stop_token_ids(adapters.model, tokenizer)
        self.rng = random.Random(cfg.seed)
        self._order: list[int] = []
        self.step = 0
        self.skipped: Counter = Counter()
        self._agent = None
        self._client = None
        self.progress = None  # lo crea train(); el smoke llama a evaluate() sin barra

    # -- cancelación ------------------------------------------------------------------------
    # SIGTERM (botón "Cancelar" del monitor) solo prende una bandera: se corta en el próximo punto
    # seguro (antes de cada ejercicio, de entrenamiento o de evaluación), nunca a mitad del paso del
    # optimizador. Un paso a medias no cuenta: los pesos quedan como al final del último completo.
    def check_cancel(self) -> None:
        if getattr(self, "cancel_requested", False):
            raise Cancelled

    def _on_cancel(self) -> None:
        cfg = self.cfg
        self.optimizer.zero_grad(set_to_none=True)
        if self.step > 0 and not (self.run_dir / f"adapter_step_{self.step:04d}").exists():
            self.a.save(self.run_dir / f"adapter_step_{self.step:04d}", self.tok, cfg,
                        {"step": self.step, "cancelled": True})
        if self.report_fn:
            self.report_fn(self.run_dir)
        self.progress.cancel()

    def _step_detail(self, what: str) -> None:
        if getattr(self, "progress", None) is not None:
            self.progress.step_detail(what)

    def _tick(self, part: str, i: int, n: int) -> None:
        self.check_cancel()
        if self.progress is not None:
            self.progress.eval_tick(part, i, n)

    def _optimizer(self, params):
        if self.device.startswith("cuda"):
            try:
                import bitsandbytes as bnb

                return bnb.optim.PagedAdamW8bit(params, lr=self.cfg.learning_rate, betas=(0.9, 0.999), weight_decay=0.01)
            except Exception as e:  # noqa: BLE001 - sin bnb se sigue con AdamW estándar
                print(f"⚠️ PagedAdamW8bit no disponible ({e}); uso AdamW")
        return torch.optim.AdamW(params, lr=self.cfg.learning_rate, betas=(0.9, 0.999), weight_decay=0.01)

    # -- datos ----------------------------------------------------------------------------
    def next_batch(self) -> list[dict]:
        """Recorre el set de entrenamiento en permutaciones sucesivas (todos pasan antes de repetir)."""
        batch = []
        while len(batch) < self.cfg.queries_per_batch:
            if not self._order:
                self._order = list(range(len(self.train_set)))
                self.rng.shuffle(self._order)
            batch.append(self.train_set[self._order.pop()])
        return batch

    def _ids(self, messages: list[dict]) -> torch.Tensor:
        return torch.tensor([encode(self.tok, messages)], device=self.device)

    # -- generación y puntuación ----------------------------------------------------------
    def generate(self, prompt_ids: torch.Tensor, *, sample: bool, max_new_tokens: int) -> torch.Tensor:
        return self.generate_batch([prompt_ids], sample=sample, max_new_tokens=max_new_tokens)[0]

    @torch.no_grad()
    def generate_batch(self, prompts: list[torch.Tensor], *, sample: bool, max_new_tokens: int) -> list[torch.Tensor]:
        """Genera para varios prompts (cada uno (1, L)) en tandas (`plan_chunks`): ordenados por largo, con
        tope de filas (`gen_batch_size`, 0 = sin tope) y de tokens de caché KV (`gen_batch_tokens`).

        La decodificación está limitada por la memoria, no por el cómputo: N secuencias juntas tardan casi
        lo mismo que una. Padding a la izquierda con máscara de atención (las posiciones salen de la
        máscara, así que cada fila ve lo mismo que si fuera sola). Cada fila se corta en su primer token
        de parada, incluido, como en una generación individual; sin parada, llegó a max_new_tokens.
        Devuelve las generaciones en el orden de `prompts`.
        """
        self.a.use("default")
        self.model.eval()
        kwargs = sampling_kwargs(self.cfg.gen_temperature, self.cfg.gen_top_p) if sample else sampling_kwargs(0.0)
        if self.cfg.gen_prefill_chunk:  # el prompt de a partes: el pico de VRAM de la tanda baja ~1/3
            kwargs["prefill_chunk_size"] = self.cfg.gen_prefill_chunk
        pad = self.tok.pad_token_id
        stops = set(self.stop_ids)
        flat = [p.view(-1) for p in prompts]
        plan = plan_chunks([int(p.shape[0]) for p in flat], max_rows=self.cfg.gen_batch_size,
                           max_tokens=self.cfg.gen_batch_tokens, new_tokens=max_new_tokens)
        self.last_gen_chunks = [len(c) for c in plan]
        out: list[torch.Tensor | None] = [None] * len(flat)
        for idx in plan:
            chunk = [flat[k] for k in idx]
            width = max(int(p.shape[0]) for p in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=chunk[0].device)
            mask = torch.zeros_like(ids)
            for r, p in enumerate(chunk):
                ids[r, width - p.shape[0]:] = p
                mask[r, width - p.shape[0]:] = 1
            gen = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                eos_token_id=self.stop_ids, pad_token_id=pad, use_cache=True, **kwargs,
            )[:, width:].detach()
            for k, row in zip(idx, gen):
                toks = row.tolist()
                end = next((j + 1 for j, t in enumerate(toks) if t in stops), len(toks))
                out[k] = row[:end]
            del gen, ids, mask  # que la caché KV de esta tanda no conviva con la de la siguiente
        return out

    def _logits(self, prompt_ids: torch.Tensor, gen_ids: torch.Tensor) -> torch.Tensor:
        """Logits que predicen cada token generado: (n, V).

        Solo se piden las últimas n+1 posiciones (`logits_to_keep`): con un prompt de 15k tokens, los
        logits de todo el prompt serían ~5 GB que no se usan. La última posición predice lo que vendría
        después del último token generado, así que se descarta.
        """
        n = int(gen_ids.shape[0])
        inp = torch.cat([prompt_ids, gen_ids.view(1, -1)], dim=1)
        out = self.model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, logits_to_keep=n + 1)
        return out.logits[0, :n]

    # -- memoria ----------------------------------------------------------------------------
    def enable_checkpointing(self) -> None:
        """Gradient checkpointing a mitad de corrida: recalcula activaciones en el backward en vez de
        guardarlas. Más lento (~30%), pero un prompt largo con gradiente entra en la VRAM."""
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.checkpointing = True

    def grade_train(self, ex: dict, prompt_ids: torch.Tensor, gen_ids: torch.Tensor):
        """`grade` con gradiente. Si se queda sin VRAM sin checkpointing, lo activa (para el resto de la
        corrida) y reintenta el mismo ejercicio; los gradientes de los anteriores ya están acumulados."""
        try:
            return self.grade(ex, prompt_ids, gen_ids, kind="train", with_grad=True)
        except torch.OutOfMemoryError:
            if self.checkpointing or not self.device.startswith("cuda"):
                raise
        # Fuera del except: así ya se soltaron los tensores del intento fallido.
        torch.cuda.empty_cache()
        print(f"⚠️ Sin VRAM puntuando {ex.get('id')} ({int(prompt_ids.shape[1]) + int(gen_ids.shape[0])} tokens) "
              "sin gradient checkpointing: lo activo para el resto de la corrida y reintento.", flush=True)
        self.enable_checkpointing()
        return self.grade(ex, prompt_ids, gen_ids, kind="train", with_grad=True)

    def grade(self, ex: dict, prompt_ids: torch.Tensor, gen_ids: torch.Tensor, *, kind: str,
              with_grad: bool, drift: bool = False):
        """Puntúa la generación con student y teacher. Devuelve (loss o None, registro) o (None, None) si no entra."""
        cfg = self.cfg
        n = int(gen_ids.shape[0])
        t_ids = self._ids(teacher_messages(ex, cfg.demo_placement))
        if t_ids.shape[1] + n > cfg.max_model_len + cfg.teacher_extra_tokens:
            self.skipped["teacher_too_long"] += 1
            return None, None

        self.a.use("default")
        self.model.train(with_grad)
        with torch.set_grad_enabled(with_grad):
            s_lp = log_probs(self._logits(prompt_ids, gen_ids), cfg.loss_temperature)
        self.a.use("teacher")
        with torch.no_grad():
            t_lp = log_probs(self._logits(t_ids, gen_ids), cfg.loss_temperature)
        self.a.use("default")

        pieces = token_bytes(self.tok, gen_ids.tolist())
        segments = segment_tokens(pieces)
        weights = token_weights(segments, cfg.segment_weights, cfg.num_loss_tokens_to_skip).to(s_lp.device)
        per_pos, parts = loss_terms(s_lp, t_lp, cfg.loss, cfg.loss_mix)
        loss = weighted_mean(per_pos, weights)
        stats = position_stats(s_lp, t_lp, gen_ids, cfg.log_top_k)
        stats["loss"] = per_pos.detach().cpu()
        stats["parts"] = {k: v.detach().cpu() for k, v in parts.items()}

        extra: dict = {
            "prompt_tokens": int(prompt_ids.shape[1]), "teacher_prompt_tokens": int(t_ids.shape[1]),
            # Cortado por max_new_tokens (no llegó a un EOS): en el agente sería un error de formato.
            "truncated": int(gen_ids[-1]) not in self.stop_ids,
        }
        if drift:
            with torch.no_grad(), self.a.base():
                b_lp = log_probs(self._logits(prompt_ids, gen_ids), cfg.loss_temperature)
            extra["drift_kl"] = round(float(forward_kl(s_lp.detach(), b_lp).mean()), 5)
        record = glog.build_record(
            kind=kind, step=self.step, exercise=ex,
            student_text=self.tok.decode(gen_ids, skip_special_tokens=True),
            gen_ids=gen_ids.tolist(), tokens=token_texts(pieces), segments=segments,
            weights=weights.tolist(), stats=stats, text_of=self.text_of, extra=extra,
        )
        return loss, record

    # -- un paso de entrenamiento ---------------------------------------------------------
    def train_step(self) -> dict:
        cfg = self.cfg
        t0 = time.time()
        batch = self.next_batch()
        records, losses = [], []
        todo = []
        for ex in batch:
            prompt_ids = self._ids(student_messages(ex))
            if prompt_ids.shape[1] > cfg.prompt_budget:  # el agente tampoco lo mandaría así
                self.skipped["student_too_long"] += 1
                continue
            todo.append((ex, prompt_ids))
        self.check_cancel()
        self._step_detail(f"generando {len(todo)} ejercicios")
        fp0 = self.a.fingerprint()
        self.last_gen_chunks = []
        _vram_phase_start()
        gens = self.generate_batch([p for _, p in todo], sample=True, max_new_tokens=cfg.max_new_tokens) if todo else []
        assert self.a.fingerprint() == fp0, "ON-POLICY VIOLADO: cambiaron los pesos durante la generación"
        vram_gen = _vram_gb()
        _vram_phase_start()
        t_gen = time.time()
        for k, ((ex, prompt_ids), gen_ids) in enumerate(zip(todo, gens), 1):
            self.check_cancel()
            self._step_detail(f"puntuando {k}/{len(todo)}")
            if gen_ids.shape[0] == 0:
                self.skipped["empty_generation"] += 1
                continue
            loss, record = self.grade_train(ex, prompt_ids, gen_ids)
            assert self.a.fingerprint() == fp0, "ON-POLICY VIOLADO: cambiaron los pesos entre generar y puntuar"
            if record is None or loss is None:
                continue
            (loss / len(batch)).backward()
            losses.append(float(loss.detach()))
            glog.append_gz(self.run_dir / "gradings_train.jsonl.gz", record)
            records.append(record)
            del loss

        grad_norm = None
        if losses:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.a.trainable_parameters(), cfg.max_grad_norm))
            self.optimizer.step()
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        # EMA del teacher DESPUÉS del paso del optimizador, para que siga los pesos ya actualizados.
        self.a.ema_update(cfg.ema_decay)
        self.step += 1
        vram_grade = _vram_gb()
        _vram_phase_start()  # suelta lo reservado: la GPU queda con lo que de verdad se usa entre pasos

        seg_kl, seg_rkl, seg_n = defaultdict(float), defaultdict(float), Counter()
        seg_part: dict[str, defaultdict] = defaultdict(lambda: defaultdict(float))
        for r in records:
            for s, v in r["kl_by_segment"].items():
                n_s = r["tokens_by_segment"][s]
                seg_kl[s] += v * n_s
                seg_rkl[s] += r["rkl_by_segment"][s] * n_s
                seg_n[s] += n_s
                for name, by_seg in r["loss_parts_by_segment"].items():
                    seg_part[name][s] += by_seg[s] * n_s
        n_tok = max(sum(r["n_tokens"] for r in records), 1)
        part_names = sorted({k for r in records for k in r["loss_parts"]})
        return {
            "step": self.step,
            "loss": round(sum(losses) / len(losses), 5) if losses else None,
            # Lo que aporta cada término a la pérdida (forward/reverse o jsd): suman `loss`.
            "loss_parts": {k: round(sum(r["loss_parts"][k] or 0 for r in records) / len(records), 5)
                           for k in part_names} if records else {},
            "kl_mean": round(sum(r["kl_mean"] * r["n_tokens"] for r in records) / n_tok, 5) if records else None,
            "rkl_mean": round(sum(r["rkl_mean"] * r["n_tokens"] for r in records) / n_tok, 5) if records else None,
            "kl_by_segment": {s: round(seg_kl[s] / seg_n[s], 5) for s in sorted(seg_n)},
            "rkl_by_segment": {s: round(seg_rkl[s] / seg_n[s], 5) for s in sorted(seg_n)},
            "loss_parts_by_segment": {k: {s: round(v / seg_n[s], 5) for s, v in sorted(d.items())}
                                      for k, d in seg_part.items()},
            "tokens_by_segment": dict(sorted(seg_n.items())),
            "valid": len(losses), "batch": len(batch),
            "exercises": [r["exercise_id"] for r in records],
            "lr": self.scheduler.get_last_lr()[0], "grad_norm": grad_norm,
            "b_norm": self.a.b_norms(),
            "skipped_total": dict(self.skipped),
            # Dónde se va el tiempo: generar (todo el paso junto) vs puntuar + backward (de a un ejercicio).
            "gen_seconds": round(t_gen - t0, 2), "grade_seconds": round(time.time() - t_gen, 2),
            "gen_tokens_mean": round(sum(int(g.shape[0]) for g in gens) / len(gens), 1) if gens else None,
            "truncated": sum(1 for r in records if r.get("truncated")),
            "gradient_checkpointing": self.checkpointing,
            "gen_chunks": list(getattr(self, "last_gen_chunks", [])),  # ejercicios por tanda de generación
            "seconds": round(time.time() - t0, 2),
            # Picos de VRAM de este paso (no desde que arrancó el proceso): generar y puntuar + backward.
            "vram_gen_gb": vram_gen, "vram_grade_gb": vram_grade,
            "vram_max_gb": max((v for v in (vram_gen, vram_grade) if v is not None), default=None),
        }

    # -- evaluación -------------------------------------------------------------------------
    def evaluate_exercises(self) -> dict:
        """Gradings sin gradiente sobre los ejercicios apartados (salida greedy del student)."""
        from paceron_common.output_format import FormatError, parse_response

        items = self.eval_set[: self.cfg.eval_exercises_limit or None]
        rows = []
        prompts = {}
        for ex in items:
            prompt_ids = self._ids(student_messages(ex))
            if prompt_ids.shape[1] <= self.cfg.prompt_budget:
                prompts[ex["id"]] = prompt_ids
        self.check_cancel()
        # Greedy, juntos (en tandas, ver plan_chunks); después se puntúa de a uno.
        gens = dict(zip(prompts, self.generate_batch(list(prompts.values()), sample=False,
                                                     max_new_tokens=self.cfg.max_new_tokens))) if prompts else {}
        for k, ex in enumerate(items, 1):
            self._tick("ejercicios", k, len(items))
            if ex["id"] not in prompts:
                continue
            prompt_ids, gen_ids = prompts[ex["id"]], gens[ex["id"]]
            if gen_ids.shape[0] == 0:
                continue
            _, record = self.grade(ex, prompt_ids, gen_ids, kind="eval", with_grad=False, drift=True)
            if record is None:
                continue
            try:
                call = parse_response(record["student_text"]).call
                fmt, name, args = True, call.name, call.arguments
            except FormatError:
                fmt, name, args = False, None, {}
            demo_call = parse_response(ex["demo"]["content"]).call
            record["checks"] = {
                "syntax_ok": fmt, "tool_match": name == demo_call.name,
                "close_chat_match": (args.get("close_chat") == demo_call.arguments.get("close_chat"))
                if demo_call.name == "refuse" else None,
            }
            glog.append_gz(self.run_dir / "gradings_eval.jsonl.gz", record)
            rows.append(record)

        def mean(key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(sum(vals) / len(vals), 5) if vals else None

        def rate(key):
            vals = [r["checks"][key] for r in rows if r["checks"][key] is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        parts = sorted({k for r in rows for k in r.get("loss_parts", {})})
        return {"n": len(rows), "kl_mean": mean("kl_mean"), "rkl_mean": mean("rkl_mean"), "loss": mean("loss"),
                "loss_parts": {k: round(sum(r["loss_parts"][k] or 0 for r in rows) / len(rows), 5) for k in parts},
                "drift_kl": mean("drift_kl"),
                "syntax_ok": rate("syntax_ok"), "tool_match": rate("tool_match"),
                "close_chat_match": rate("close_chat_match")}

    def evaluate_sandbox(self) -> dict:
        from . import sandbox

        if self._agent is None:
            self._client = sandbox.HFChatClient(self.a, self.tok, self.device, self.cfg.sandbox_guardrails)
            self._agent = sandbox.build_agent(self.cfg, self._client)
        cases = self.cases[: self.cfg.sandbox_limit or None]
        detail_path = self.run_dir / f"sandbox_step_{self.step:04d}.jsonl"
        detail_path.unlink(missing_ok=True)
        results = []
        for k, case in enumerate(cases, 1):
            self._tick("sandbox", k, len(cases))
            res = sandbox.run_case(self._agent, self._client, case)
            glog.append_jsonl(detail_path, res)
            results.append(res)
        return sandbox.summarize(results)

    def evaluate(self) -> dict:
        t0 = time.time()
        if self.progress is not None:
            n_items = len(self.eval_set[: self.cfg.eval_exercises_limit or None])
            n_items += len(self.cases[: self.cfg.sandbox_limit or None]) if self.cases else 0
            self.progress.eval_start(self.step, n_items)
        summary = {"step": self.step, "exercises": self.evaluate_exercises()}
        if self.cases:
            summary["sandbox"] = self.evaluate_sandbox()
        summary["seconds"] = round(time.time() - t0, 1)
        glog.append_jsonl(self.run_dir / "evals.jsonl", summary)
        self.a.use("default")
        if self.progress is not None:
            self.progress.eval_end()
        return summary

    # -- bucle -----------------------------------------------------------------------------
    def train(self) -> str:
        """Devuelve "terminada" o "cancelada"."""
        from .progress import Progress

        if getattr(self, "progress", None) is None:  # step_03 la crea antes, mientras carga el modelo
            self.progress = Progress(self.run_dir, self.cfg.steps, self.cfg.eval_every, self.cfg.eval_at_start)
        try:
            self._train_loop()
        except Cancelled:
            self._on_cancel()
            return "cancelada"
        return "terminada"

    def _train_loop(self) -> None:
        cfg = self.cfg
        if cfg.eval_at_start:
            print_eval(self.evaluate())
        for _ in range(cfg.steps):
            self.check_cancel()
            m = self.train_step()
            glog.append_jsonl(self.run_dir / "steps.jsonl", m)
            print_step(m, cfg.steps)
            self.progress.step_done(self.step, m["seconds"])
            last = self.step == cfg.steps
            if cfg.eval_every and self.step % cfg.eval_every == 0 and not last:
                print_eval(self.evaluate())
            if cfg.save_every and self.step % cfg.save_every == 0 and not last:
                self.a.save(self.run_dir / f"adapter_step_{self.step:04d}", self.tok, cfg, {"step": self.step})
            if self.report_fn and cfg.report_every and self.step % cfg.report_every == 0:
                self.report_fn(self.run_dir)
        print_eval(self.evaluate())
        self.a.save(self.run_dir / "adapter", self.tok, cfg, {"step": self.step, "skipped": dict(self.skipped)})
        if self.report_fn:
            self.report_fn(self.run_dir)
        self.progress.finish()


class Cancelled(Exception):
    """Se pidió cancelar la corrida (SIGTERM)."""


def cancel_handler(trainer: SDFTTrainer):
    """Manejador de SIGTERM: marca la cancelación; el trainer corta en el próximo punto seguro."""

    def handler(signum, frame) -> None:
        trainer.cancel_requested = True
        print("\nCancelación pedida: corto antes del próximo ejercicio y guardo lo hecho…", flush=True)

    return handler


def _fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def print_step(m: dict, total: int) -> None:
    segs = " ".join(f"{s}={v:.3f}" for s, v in m["kl_by_segment"].items())
    parts = " ".join(f"{k}={_fmt(v)}" for k, v in m.get("loss_parts", {}).items())
    print(f"[paso {m['step']:>4}/{total}] loss={_fmt(m['loss'])} ({parts}) KL={_fmt(m['kl_mean'])} "
          f"KLr={_fmt(m.get('rkl_mean'))} | KL por segmento: {segs} | "
          f"válidos {m['valid']}/{m['batch']} lr={m['lr']:.2e} |g|={_fmt(m['grad_norm'], 3)} "
          f"{m['seconds']}s (generar {m.get('gen_seconds')}s en tandas {m.get('gen_chunks')}, "
          f"puntuar {m.get('grade_seconds')}s, ~{m.get('gen_tokens_mean')} tokens, {m.get('truncated')} cortadas) "
          f"VRAM generar={m.get('vram_gen_gb')}GB puntuar={m.get('vram_grade_gb')}GB", flush=True)


def print_eval(s: dict) -> None:
    e = s["exercises"]
    print(f"\n=== Evaluación en el paso {s['step']} ({s['seconds']}s) ===")
    print(f"Ejercicios apartados ({e['n']}): KL(teacher‖student)={_fmt(e['kl_mean'])} "
          f"KL(student‖teacher)={_fmt(e.get('rkl_mean'))} "
          f"drift KL(base‖student)={_fmt(e['drift_kl'])} sintaxis={e['syntax_ok']} herramienta={e['tool_match']} "
          f"close_chat={e['close_chat_match']}")
    if "sandbox" in s:
        sb = s["sandbox"]

        def r(k):
            v = sb.get(k)
            return f"{v['ok']}/{v['n']}" if v else "—"

        print(f"Sandbox ({sb['cases']} casos): éxito {r('success')} · sección en ≤3 búsquedas {r('retrieval_hit_within_3')} "
              f"(1ra: {r('retrieval_hit_first')}) · herramienta {r('tool_ok')} "
              f"(por iteración {sb['tool_ok_per_iteration']['ok']}/{sb['tool_ok_per_iteration']['n']}) · "
              f"close_chat {r('close_chat_ok')} · sintaxis {r('syntax_ok')} "
              f"(sin contar el </tool_call> final: {r('syntax_lenient_ok')})")
    print(flush=True)
