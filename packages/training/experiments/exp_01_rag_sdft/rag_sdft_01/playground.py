"""Sandbox de prompts del monitor: elegir un dato de prueba, editar sus mensajes (system prompt incluido)
y generar el próximo mensaje con Qwen, viendo el top-k de tokens en cada posición.

Memoria (pedido de Juan): un solo backbone por proceso.
- Engine guarda UNA copia del modelo base (4-bit en GPU). Los LoRA de las corridas se cargan sobre ese
  mismo backbone con peft (load_adapter), una sola vez cada uno, y se elige cuál usar en cada
  generación. "base" = con los adapters apagados (disable_adapter), sin cargar otra copia.
- La API no carga el modelo si hay un entrenamiento corriendo (ese proceso ya tiene su backbone) y lo
  libera antes de lanzar una corrida o una grilla.

Probabilidades del top-k: `logprob` es la del modelo (softmax de los logits crudos) y `logprob_final` la
que usó generate después de los procesadores: repetition_penalty y, si se muestrea, temperatura, top_k y
top_p. Por defecto, sin penalización y sin top_k, como el entrenamiento y el agente (model.sampling_kwargs):
el generation_config de Qwen trae repetition_penalty 1.05 y top_k=20, y acá se pueden volver a poner
para comparar.
"""

from __future__ import annotations

import gc
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import Config
from .data import read_jsonl

ROLES = ("system", "user", "assistant", "tool")
ADAPTER_DIR = re.compile(r"^adapter(_step_\d{4})?$")
_QUERY = re.compile(r"<query>\s*(.*?)\s*</query>", re.S)
_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) \(([^)]+)\)$")


def vram_needed_mb(cfg) -> int:
    """Lo que ocupa una copia del modelo para inferencia: pesos (4 bits ≈ 0,7 GB por cada mil millones de
    parámetros con la cuantización doble; si no, 2 GB) + ~1,5 GB de caché KV y activaciones."""
    m = re.search(r"(\d+(?:\.\d+)?)B", cfg.model_name)
    billions = float(m.group(1)) if m else 7.0
    per_billion = 700 if getattr(cfg, "load_in_4bit", False) else 2048
    return int(billions * per_billion + 1536)


class Busy(RuntimeError):
    """El motor está cargando, generando o no tiene modelo: la API lo devuelve como 409."""


# -- datos de prueba ---------------------------------------------------------------------------
def _question(messages: list[dict]) -> str:
    for m in messages:
        if m["role"] == "user" and (q := _QUERY.search(m["content"])):
            return q.group(1)
    return ""


def load_items(data_dir: Path, system: str | None) -> list[dict]:
    """Ejercicios de entrenamiento y apartados (prefijo + demo de DeepSeek) y casos del sandbox (system +
    primer mensaje del usuario, como lo arma el agente). Con el system prompt de hoy si se pasa."""
    items: list[dict] = []
    for split, fname in (("eval", "eval.jsonl"), ("train", "train.jsonl")):
        path = data_dir / fname
        if not path.exists():
            continue
        for ex in read_jsonl(path):
            msgs = [dict(m) for m in ex["prefix"]]
            if system is not None and msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] = system
            items.append({
                "id": ex["id"], "split": split, "source": ex.get("source") or ex["id"].split(":", 1)[0],
                "question": _question(msgs), "turn": sum(m["role"] == "assistant" for m in msgs),
                "messages": msgs, "demo": ex.get("demo", {}).get("content"),
            })
    path = data_dir / "sandbox_cases.jsonl"
    if path.exists() and system is not None:
        from paceron_harness.context import User, user_message

        for case in read_jsonl(path):
            fecha, tz = _DATE.match(case["date"]).groups()
            now = datetime.strptime(fecha, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(tz))
            first = case["turns"][0]
            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": user_message(User(case["user"], tuple(case["roles"]), tz), now, first["text"])}]
            items.append({
                "id": f"sandbox:{case['id']}", "split": "sandbox", "source": case["kind"], "question": first["text"],
                "turn": 0, "messages": msgs, "demo": None, "expect": first["expect"],
            })
    return items


def summary(item: dict) -> dict:
    return {k: item.get(k) for k in ("id", "split", "source", "question", "turn", "expect")} | {
        "n_messages": len(item["messages"]), "has_demo": bool(item.get("demo"))}


def validate_messages(messages: list[dict]) -> list[dict]:
    if not messages:
        raise ValueError("Hace falta al menos un mensaje")
    out = []
    for i, m in enumerate(messages):
        if m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise ValueError(f"Mensaje {i + 1}: role en {ROLES} y content de texto")
        out.append({"role": m["role"], "content": m["content"]})
    if sum(len(m["content"]) for m in out) > 400_000:
        raise ValueError("Los mensajes son demasiado largos")
    return out


def parse_check(text: str) -> dict:
    """¿Lo aceptaría el agente? Mismo parser que paceron_harness."""
    from paceron_common.output_format import FormatError, parse_response

    try:
        r = parse_response(text)
    except FormatError as e:
        return {"ok": False, "error": e.reason}
    return {"ok": True, "tool": r.call.name, "arguments": r.call.arguments}


# -- motor ---------------------------------------------------------------------------------------
class HFBackend:
    """Qwen con transformers: un backbone, adapters de peft encima."""

    def __init__(self):
        self.model = self.tok = None
        self.peft = False

    def load(self, cfg: Config) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .model import DTYPES, stop_token_ids

        self.tok = AutoTokenizer.from_pretrained(cfg.model_name)
        kwargs: dict = {"dtype": DTYPES[cfg.dtype]}
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=DTYPES[cfg.dtype])
            kwargs["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
        if not cfg.load_in_4bit:
            model.to(cfg.device)
        model.eval()
        model.config.use_cache = True
        self.model, self.device = model, cfg.device
        self.stop_ids = stop_token_ids(model, self.tok)
        self.torch = torch
        gc_ = model.generation_config
        self.defaults = {"repetition_penalty": 1.0, "sample_top_k": 0,
                         "model_repetition_penalty": float(gc_.repetition_penalty or 1.0),
                         "model_top_k": int(gc_.top_k or 0)}

    def add_adapter(self, name: str, path: Path) -> None:
        """Sobre el mismo backbone: peft inyecta las capas LoRA en los módulos que ya existen."""
        from peft import PeftModel

        if not self.peft:
            self.model = PeftModel.from_pretrained(self.model, str(path), adapter_name=name)
            self.peft = True
        else:
            self.model.load_adapter(str(path), adapter_name=name)
        self.model.eval()

    def generate(self, messages: list[dict], adapter: str | None, *, max_new_tokens: int, temperature: float,
                 top_p: float, seed: int, top_k: int, repetition_penalty: float | None = None,
                 sample_top_k: int | None = None, guardrails: bool = False) -> dict:
        import contextlib

        from .data import render

        torch = self.torch
        enc = self.tok(render(self.tok, messages), add_special_tokens=False, return_tensors="pt").to(self.device)
        n_prompt = int(enc["input_ids"].shape[1])
        rep = self.defaults["repetition_penalty"] if repetition_penalty is None else repetition_penalty
        stk = self.defaults["sample_top_k"] if sample_top_k is None else sample_top_k
        # Todo explícito: si no, generate completa con el generation_config del modelo.
        from .model import sampling_kwargs

        sampling = {**sampling_kwargs(temperature, top_p), "repetition_penalty": rep}
        if temperature > 0:
            sampling["top_k"] = stk
        if guardrails:
            from transformers import LogitsProcessorList

            from .guardrails import GuardrailProcessor

            sampling["logits_processor"] = LogitsProcessorList([GuardrailProcessor(self.tok, self.stop_ids, n_prompt)])
        if adapter is None:
            ctx = self.model.disable_adapter() if self.peft else contextlib.nullcontext()
        else:
            self.model.set_adapter(adapter)
            ctx = contextlib.nullcontext()
        torch.manual_seed(seed)
        with ctx, torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, eos_token_id=self.stop_ids, pad_token_id=self.tok.pad_token_id
                or self.tok.eos_token_id, use_cache=True, output_logits=True, output_scores=True, return_dict_in_generate=True,
                **sampling)
        gen = out.sequences[0][n_prompt:].tolist()
        tokens = []
        for i, tid in enumerate(gen):
            logp = torch.log_softmax(out.logits[i][0].float(), dim=-1)
            fin = torch.log_softmax(out.scores[i][0].float(), dim=-1)
            top = logp.topk(top_k)
            tokens.append({
                "id": tid, "text": self.tok.decode([tid]), "logprob": float(logp[tid]),
                "logprob_final": _finite(fin[tid]), "rank": int((logp > logp[tid]).sum()) + 1,
                "top": [{"id": int(j), "text": self.tok.decode([int(j)]), "logprob": float(v),
                         "logprob_final": _finite(fin[int(j)])}
                        for v, j in zip(top.values.tolist(), top.indices.tolist())],
            })
        finish = "eos" if gen and gen[-1] in self.stop_ids else "length"
        return {"text": self.tok.decode(gen, skip_special_tokens=True), "tokens": tokens,
                "prompt_tokens": n_prompt, "finish": finish, "stop_ids": self.stop_ids,
                "repetition_penalty": rep, "sample_top_k": stk if temperature > 0 else None}

    def close(self) -> None:
        self.model = self.tok = None
        self.peft = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _finite(x) -> float | None:
    """-inf (token descartado por top_k/top_p) no entra en JSON: va como None."""
    v = float(x)
    return v if v > float("-inf") else None


class Engine:
    """Estado del modelo del sandbox. Thread-safe: una carga y una generación a la vez."""

    def __init__(self, cfg: Config, backend_factory=HFBackend):
        self.cfg, self.backend_factory = cfg, backend_factory
        self.backend = None
        self.state, self.error, self.loaded_at = "vacío", None, None
        self.adapters: dict[str, str] = {}  # nombre -> ruta, cada uno cargado una sola vez
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def status(self) -> dict:
        return {"state": self.state, "error": self.error, "model": self.cfg.model_name,
                "model_defaults": getattr(self.backend, "defaults", None),
                "load_in_4bit": self.cfg.load_in_4bit, "device": self.cfg.device,
                "adapters_loaded": sorted(self.adapters), "loaded_at": self.loaded_at}

    def load(self, wait: bool = False) -> None:
        with self._lock:
            if self.state in ("cargando", "listo", "generando"):
                return
            self.state, self.error = "cargando", None
            self._thread = threading.Thread(target=self._load, daemon=True)
            self._thread.start()
        if wait:
            self._thread.join()

    def _load(self) -> None:
        backend = self.backend_factory()
        try:
            backend.load(self.cfg)
        except Exception as e:  # noqa: BLE001 — se muestra en la página
            backend.close()
            with self._lock:
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
            return
        with self._lock:
            self.backend, self.state, self.loaded_at = backend, "listo", time.time()

    def unload(self) -> bool:
        with self._lock:
            if self.state in ("cargando", "generando"):
                raise Busy(f"El modelo está {self.state}: esperá a que termine")
            had = self.backend is not None
            if had:
                self.backend.close()
            self.backend, self.adapters, self.state, self.loaded_at = None, {}, "vacío", None
            return had

    def generate(self, messages: list[dict], adapter: tuple[str, Path] | None = None, *, max_new_tokens: int,
                 temperature: float = 0.0, top_p: float = 1.0, seed: int = 0, top_k: int = 10,
                 repetition_penalty: float | None = None, sample_top_k: int | None = None,
                 guardrails: bool = False) -> dict:
        with self._lock:
            if self.state != "listo":
                raise Busy("El modelo no está listo" if self.state != "generando" else "Ya hay una generación en curso")
            self.state = "generando"
        try:
            name = None
            if adapter is not None:
                name, path = adapter
                if name not in self.adapters:
                    self.backend.add_adapter(_peft_name(name), path)
                    self.adapters[name] = str(path)
                name = _peft_name(name)
            t0 = time.time()
            out = self.backend.generate(messages, name, max_new_tokens=max_new_tokens, temperature=temperature,
                                        top_p=top_p, seed=seed, top_k=top_k, repetition_penalty=repetition_penalty,
                                        sample_top_k=sample_top_k, guardrails=guardrails)
            out["seconds"] = round(time.time() - t0, 2)
            out["parse"] = parse_check(out["text"])
            return out
        finally:
            with self._lock:
                if self.state == "generando":
                    self.state = "listo"


def _peft_name(name: str) -> str:
    """peft no acepta '.' ni '/' en nombres de adapter."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def available_adapters(runs_dir: Path, model_name: str) -> list[dict]:
    """Adapters guardados por las corridas (final y checkpoints) del mismo modelo base."""
    out = []
    if not runs_dir.exists():
        return out
    for cfg_path in sorted(runs_dir.glob("**/adapter*/adapter_config.json")):
        d = cfg_path.parent
        if not ADAPTER_DIR.match(d.name):
            continue
        try:
            base_model = json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
        except (OSError, ValueError):
            continue
        if base_model and base_model != model_name:
            continue
        rel = d.relative_to(runs_dir).as_posix()
        out.append({"name": rel, "run": d.parent.relative_to(runs_dir).as_posix(), "checkpoint": d.name})
    return out
