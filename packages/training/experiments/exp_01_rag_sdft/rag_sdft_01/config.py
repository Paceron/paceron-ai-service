"""Configuración del experimento: config.yaml + overrides `clave=valor` desde la línea de comandos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
# packages/training/experiments/exp_01_rag_sdft -> raíz del repo
REPO_ROOT = EXPERIMENT_DIR.parents[3]

SEGMENTS = ("thinking", "tool_name", "argument", "tool_call_syntax", "other")


@dataclass
class Config:
    run_name: str = "auto"
    seed: int = 42

    # Datos (rutas relativas a la raíz del repo)
    dataset: str = "var/dataset/rag_ejercicios.jsonl"
    questions: str = "var/preguntas/preguntas.jsonl"
    scenarios: list[str] = field(
        default_factory=lambda: ["var/escenarios/refusals.json", "var/escenarios/no_documentadas.json"]
    )
    output_dir: str = "var/trainings/exp_01_rag_sdft"
    eval_fraction: float = 0.15

    # Modelo
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    dtype: str = "bfloat16"
    device: str = "cuda"
    gradient_checkpointing: bool = True

    # LoRA (LoRA-FA: A congelada, solo se entrena B -> la EMA del teacher es exacta)
    lora_r: int = 16
    lora_alpha: int = 32
    freeze_a: bool = True
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    # SDFT
    steps: int = 64
    queries_per_batch: int = 2
    learning_rate: float = 2e-4
    warmup_steps: int = 6
    ema_decay: float = 0.997
    # Divergencia de la pérdida (ver losses.py): forward | reverse | mixed | jsd.
    # loss_mix: 0 = como la forward (cubre), 1 = como la reverse (elige). mixed con 0.5 es la KL
    # simétrica; en jsd es el β de GKD.
    loss: str = "mixed"
    loss_mix: float = 0.5
    loss_temperature: float = 1.0
    max_grad_norm: float = 1.0
    # Topes de generación y contexto: los MISMOS que el RagAgent en producción (Settings de
    # paceron_common: PACERON_MAX_OUTPUT_TOKENS y PACERON_MAX_MODEL_LEN). null = tomarlos de ahí.
    # El corte es siempre por el mismo motivo que en el agente: EOS del modelo o max_new_tokens.
    max_new_tokens: int | None = None
    max_model_len: int | None = None
    teacher_extra_tokens: int = 2048  # el teacher ve además la demostración: margen sobre max_model_len
    gen_temperature: float = 0.7
    gen_top_p: float = 0.9
    # Generaciones juntas en un mismo generate (los ejercicios de un paso, o de la evaluación). Se
    # ordenan por largo y se arman tandas con dos topes: filas (0 = sin tope) y tokens de caché KV,
    # filas × (prompt más largo + max_new_tokens) (0 = sin tope). 65536 ≈ 3.7 GB de KV en el 7B;
    # con prompts de ~3k tokens entran los 10 ejercicios de un paso. Bajalo si se queda sin VRAM.
    gen_batch_size: int = 0
    gen_batch_tokens: int = 65536
    # El prompt de la tanda se procesa de a este número de posiciones (prefill por partes): el pico de
    # VRAM al generar 8 × 3.3k tokens baja de 15.7 a 10.6 GB, sin generar más lento. Con relleno a la
    # izquierda cambia apenas la numérica (como juntar en batch). 0 = todo el prompt de una vez.
    gen_prefill_chunk: int = 1024
    demo_placement: str = "extra_user"  # extra_user | system
    segment_weights: dict[str, float] = field(default_factory=lambda: {s: 1.0 for s in SEGMENTS})
    num_loss_tokens_to_skip: int = 0

    # Registro y evaluación
    log_top_k: int = 10
    eval_every: int = 16  # 0 = solo al principio y al final
    # La evaluación del paso 0 es la del modelo base: en una grilla con la misma semilla da igual en
    # todas las corridas, así que la grilla la hace una sola vez.
    eval_at_start: bool = True
    eval_exercises_limit: int = 0  # 0 = todos los ejercicios de evaluación (gradings con KL)
    sandbox_limit: int = 0  # 0 = todos los casos del sandbox
    # Secciones que traen la misma información que la esperada en un caso del sandbox: traer
    # cualquiera cuenta como acierto de búsqueda. {sección esperada: [otras secciones válidas]}
    sandbox_extra_sections: dict[str, list[str]] = field(default_factory=dict)
    # Guardrails de generación en el sandbox (los mismos que pone el motor en producción). Apagados por
    # defecto: así el sandbox mide el modelo crudo y se puede comparar con las corridas anteriores.
    sandbox_guardrails: bool = False
    embedder_device: str = "cuda"
    index_cache: str = "~/.cache/paceron-ai"
    report_every: int = 8
    report_max_train_records: int = 60
    save_every: int = 0  # 0 = solo al final

    @property
    def prompt_budget(self) -> int:
        """Igual que el agente: max_model_len - max_output_tokens."""
        return self.max_model_len - self.max_new_tokens

    def resolve(self, path: str) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else REPO_ROOT / p

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_override(item: str) -> tuple[str, object]:
    key, sep, raw = item.partition("=")
    if not sep:
        raise ValueError(f"Override inválido {item!r}: se espera clave=valor")
    return key.strip(), yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    data: dict = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides or []:
        key, value = _parse_override(item)
        if "." in key:  # segment_weights.thinking=0
            head, tail = key.split(".", 1)
            data.setdefault(head, {})[tail] = value
        else:
            data[key] = value
    known = {f.name: f.type for f in fields(Config)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Claves desconocidas en la config: {sorted(unknown)}")
    for key, value in data.items():  # PyYAML lee `1e-5` (sin punto) como texto, no como float
        if isinstance(value, str) and known[key] in ("float", "int", "int | None"):
            try:
                data[key] = float(value) if known[key] == "float" else int(value)
            except ValueError:
                raise ValueError(f"{key} tiene que ser un número, no {value!r}") from None
    cfg = Config(**data)
    weights = {s: 1.0 for s in SEGMENTS}
    weights.update(cfg.segment_weights)
    bad = set(weights) - set(SEGMENTS)
    if bad:
        raise ValueError(f"Segmentos desconocidos en segment_weights: {sorted(bad)}")
    cfg.segment_weights = weights
    if cfg.max_new_tokens is None or cfg.max_model_len is None:
        from paceron_common.settings import generation_limits, load_env_file

        load_env_file(REPO_ROOT / ".env")  # puede no existir (pod de entrenamiento): quedan los defaults
        model_len, output_tokens = generation_limits()
        cfg.max_new_tokens = cfg.max_new_tokens or output_tokens
        cfg.max_model_len = cfg.max_model_len or model_len
    if cfg.loss not in ("forward", "reverse", "mixed", "jsd"):
        raise ValueError("loss debe ser forward, reverse, mixed o jsd")
    if not 0.0 <= cfg.loss_mix <= 1.0 or (cfg.loss == "jsd" and cfg.loss_mix in (0.0, 1.0)):
        raise ValueError("loss_mix va de 0 a 1 (en jsd, sin incluir los extremos)")
    if cfg.demo_placement not in ("extra_user", "system"):
        raise ValueError("demo_placement debe ser extra_user o system")
    return cfg
