"""Configuración del servicio, leída de variables de entorno (o de un .env que carga quien arranca)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

_MODEL_PREFIX = "PACERON_MODEL_"


class SettingsError(Exception):
    """Falta una variable obligatoria o tiene un valor inválido."""


def load_env_file(path: Path | str = ".env") -> None:
    """Carga un .env simple (KEY=VALUE) sin pisar variables ya definidas. Si no existe, no hace nada."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SettingsError(f"{name} tiene que ser un entero (vino {raw!r})") from None


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}


def _bool(env: Mapping[str, str], name: str) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise SettingsError(f"{name} tiene que ser 1/0, true/false, yes/no u on/off (vino {raw!r})")


def _list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(",") if p.strip())


# Tope de un turno del agente según dónde corre el modelo. En CPU (llama.cpp) Qwen 7B genera a unos 4 tokens/s
# y un turno con dos búsquedas tarda cerca de dos minutos, así que necesita bastante más margen que en GPU.
# El backend y el front leen el `device` de /health y esperan un poco más que esto.
TURN_TIMEOUT_S = {"gpu": 120, "cpu": 600}


def engine_device(engine: str) -> str:
    """Dónde corre el modelo: llama.cpp es como lo corremos en CPU; vLLM va en GPU y OpenRouter es remoto (GPU)."""
    return "cpu" if engine == "llamacpp" else "gpu"


@dataclass(frozen=True)
class Settings:
    service_token: str
    admin_token: str
    engine: str = "openrouter"
    engine_url: str = "http://127.0.0.1:8099/v1"
    adapters: tuple[str, ...] = ()
    models_by_harness: dict[str, str] = field(default_factory=dict)
    openrouter_key: str | None = None
    openrouter_model: str = "deepseek/deepseek-chat-v3.1"
    db: str = "var/paceron.db"
    cache: str = "~/.cache/paceron-ai"
    corpus: str = "corpus/rag"
    embedder_device: str = "cpu"
    parallel: int = 2
    max_queue: int = 20
    # Solo para tests: pisa el tope del turno que sale del dispositivo (turn_timeout_s).
    timeout_s: int | None = None
    max_text: int = 1000
    max_model_len: int = 16384
    max_output_tokens: int = 1024
    debug_ui: bool = False
    # Guardrails de generación en vLLM y llama.cpp (paceron_common.guardrails). Apagarlos solo para ver el
    # modelo crudo.
    guardrails: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env

        service_token = (env.get("AI_SERVICE_TOKEN") or "").strip()
        if not service_token:
            raise SettingsError("Falta AI_SERVICE_TOKEN: sin token el servicio no arranca.")
        admin_token = (env.get("AI_ADMIN_TOKEN") or "").strip()
        if not admin_token:
            log.warning("AI_ADMIN_TOKEN no está definido: el admin usa el token de servicio.")
            admin_token = service_token

        models = {
            k[len(_MODEL_PREFIX):].lower(): v.strip()
            for k, v in env.items()
            if k.startswith(_MODEL_PREFIX) and v.strip()
        }

        d = cls.__dataclass_fields__
        return cls(
            service_token=service_token,
            admin_token=admin_token,
            engine=env.get("PACERON_ENGINE", d["engine"].default),
            engine_url=env.get("PACERON_ENGINE_URL", d["engine_url"].default),
            adapters=_list(env.get("PACERON_ADAPTERS")),
            models_by_harness=models,
            openrouter_key=env.get("OPENROUTER_API_KEY") or None,
            openrouter_model=env.get("PACERON_OPENROUTER_MODEL", d["openrouter_model"].default),
            db=env.get("PACERON_DB", d["db"].default),
            cache=env.get("PACERON_CACHE", d["cache"].default),
            corpus=env.get("PACERON_CORPUS", d["corpus"].default),
            embedder_device=env.get("PACERON_EMBEDDER_DEVICE", d["embedder_device"].default),
            parallel=_int(env, "PACERON_PARALLEL", d["parallel"].default),
            max_queue=_int(env, "PACERON_MAX_QUEUE", d["max_queue"].default),
            max_text=_int(env, "PACERON_MAX_TEXT", d["max_text"].default),
            max_model_len=_int(env, "PACERON_MAX_MODEL_LEN", d["max_model_len"].default),
            max_output_tokens=_int(env, "PACERON_MAX_OUTPUT_TOKENS", d["max_output_tokens"].default),
            debug_ui=_bool(env, "PACERON_DEBUG_UI"),
            guardrails=_bool(env, "PACERON_GUARDRAILS") if env.get("PACERON_GUARDRAILS") else True,
        )

    @property
    def device(self) -> str:
        return engine_device(self.engine)

    @property
    def turn_timeout_s(self) -> int:
        return self.timeout_s or TURN_TIMEOUT_S[self.device]


def generation_limits(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    """(max_model_len, max_output_tokens) con las mismas variables y defaults que Settings, sin pedir
    los tokens del servicio: lo usa el entrenamiento, que necesita los mismos topes que el agente."""
    env = os.environ if env is None else env
    d = Settings.__dataclass_fields__
    return (_int(env, "PACERON_MAX_MODEL_LEN", d["max_model_len"].default),
            _int(env, "PACERON_MAX_OUTPUT_TOKENS", d["max_output_tokens"].default))
