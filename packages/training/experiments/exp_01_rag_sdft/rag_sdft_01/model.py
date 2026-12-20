"""Backbone (Qwen2.5, 4-bit NF4 en GPU) con dos adapters LoRA sobre los mismos pesos, como en exp-01:
- 'default': el student, se entrena por gradiente. Nunca ve la demostración.
- 'teacher': EMA del student. Ve la demostración. Nunca se entrena por gradiente.

Con LoRA-FA (A congelada, solo B entrenable) la EMA es exacta: EMA(B·A) = EMA(B)·A.
El modelo base (sin adapters) se obtiene con disable_adapter() y sirve para medir el drift.

Ojo con peft: set_adapter(nombre) vuelve entrenable al adapter activo (incluida su A) y congela el
resto. Por eso todo cambio de adapter pasa por Adapters.use(), que reaplica la política.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch

from .config import Config

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_backbone(cfg: Config):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict = {"dtype": DTYPES[cfg.dtype]}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=DTYPES[cfg.dtype],
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    if not cfg.load_in_4bit:
        model.to(cfg.device)
    if cfg.load_in_4bit:
        # No usamos prepare_model_for_kbit_training de PEFT: pasa a float32 todo lo no cuantizado. En el
        # 7B eso es embed_tokens + lm_head (+2.2 GB) y, como el embedding sale en float32, TODAS las
        # activaciones viajan en float32 por las 28 capas: el doble de VRAM al procesar el prompt (una
        # tanda de 8 × 3.3k tokens pasaba de 8 a 20.7 GB). Medido en la A5000 del pod.
        for p in model.parameters():
            p.requires_grad_(False)
        fp32_lm_head(model)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    return model, tokenizer


def fp32_lm_head(model) -> bool:
    """Solo el lm_head en float32: los logits (y de ahí las KL) salen con precisión completa, sin
    arrastrar activaciones en float32 por todo el modelo. En bf16 la resolución de un logit de ~20 es
    0.125, demasiado gruesa para la KL. Con logits_to_keep se aplica a pocas posiciones, así que el
    costo es solo su peso (+1.1 GB en el 7B). Si está atado al embedding (Qwen 0.5B) no se toca.
    Devuelve si lo pasó a float32."""
    head, emb = model.get_output_embeddings(), model.get_input_embeddings()
    if head is None or emb is None or head.weight is emb.weight or head.weight.dtype == torch.float32:
        return False
    head.float()
    head.register_forward_pre_hook(lambda mod, args: (args[0].to(mod.weight.dtype), *args[1:]))
    return True


def stop_token_ids(model, tokenizer) -> list[int]:
    """Los EOS con los que corta el motor en producción (generation_config del modelo, como vLLM y
    llama.cpp); si no hay, <|im_end|> y el eos del tokenizer."""
    gc = getattr(model, "generation_config", None)
    eos = getattr(gc, "eos_token_id", None)
    ids = [eos] if isinstance(eos, int) else list(eos or [])
    if not ids:
        ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    return sorted({i for i in ids if isinstance(i, int) and i >= 0})


def sampling_kwargs(temperature: float, top_p: float = 1.0) -> dict:
    """Parámetros de muestreo explícitos para generate. Si no se pasan, transformers completa con el
    generation_config del modelo, y el de Qwen trae repetition_penalty (1.05 en el 7B) y top_k=20: el
    on-policy no saldría de la distribución del student y la evaluación greedy tendría penalización.
    Sin penalización y sin top_k, igual que el agente (paceron_engine los manda explícitos)."""
    if temperature <= 0:
        return {"do_sample": False, "temperature": None, "top_p": None, "top_k": 0, "repetition_penalty": 1.0}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0, "repetition_penalty": 1.0}


class Adapters:
    def __init__(self, model, cfg: Config):
        from peft import LoraConfig, TaskType, get_peft_model

        lora = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, target_modules=list(cfg.target_modules),
            lora_dropout=0.0, bias="none", task_type=TaskType.CAUSAL_LM,
        )
        self.freeze_a = cfg.freeze_a
        self.model = get_peft_model(model, lora, adapter_name="default")
        self.model.add_adapter("teacher", lora)
        params = dict(self.model.named_parameters())
        self.lora_params = [(n, p) for n, p in params.items() if "lora_" in n]
        # El teacher arranca idéntico al student (A y B).
        with torch.no_grad():
            for n, p in self.lora_params:
                if ".default." in n:
                    params[n.replace(".default.", ".teacher.")].data.copy_(p.data)
        self.ema_pairs = [
            (p, params[n.replace(".default.", ".teacher.")])
            for n, p in self.lora_params
            if ".default." in n and not (self.freeze_a and "lora_A" in n)
        ]
        self.use("default")

    # -- adapters ---------------------------------------------------------------------
    def _enforce(self) -> None:
        for n, p in self.lora_params:
            p.requires_grad_(".default." in n and not (self.freeze_a and "lora_A" in n))

    def use(self, name: str) -> None:
        self.model.set_adapter(name)
        self._enforce()

    @contextlib.contextmanager
    def base(self):
        """Modelo base sin adapters (= estado inicial del student, porque B arranca en cero)."""
        with self.model.disable_adapter():
            yield

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for n, p in self.lora_params if p.requires_grad]

    # -- EMA y guardia on-policy ------------------------------------------------------
    @torch.no_grad()
    def ema_update(self, decay: float) -> None:
        for p_student, p_teacher in self.ema_pairs:
            p_teacher.data.mul_(decay).add_(p_student.data, alpha=1 - decay)

    @torch.no_grad()
    def fingerprint(self) -> float:
        """Huella de los pesos entrenables del student: no puede cambiar entre generar y puntuar."""
        return float(sum(p.detach().float().sum().item() for p in self.trainable_parameters()))

    @torch.no_grad()
    def b_norms(self) -> dict[str, float]:
        """Norma de las B del student por tipo de módulo (cuánto se movió cada parte)."""
        out: dict[str, float] = {}
        for n, p in self.lora_params:
            if ".default." in n and "lora_B" in n:
                module = n.split(".lora_B")[0].rsplit(".", 1)[-1]
                out[module] = out.get(module, 0.0) + float(p.detach().float().pow(2).sum().item())
        return {k: v ** 0.5 for k, v in sorted(out.items())}

    def save(self, path: Path, tokenizer, cfg: Config, extra: dict | None = None) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.use("default")
        self.model.save_pretrained(str(path), selected_adapters=["default"])
        tokenizer.save_pretrained(str(path))
        meta = {"experiment": "exp_01_rag_sdft", "config": cfg.to_dict(), **(extra or {})}
        (path / "sdft_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
