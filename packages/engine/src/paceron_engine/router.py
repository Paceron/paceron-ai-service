"""Elige el cliente de chat de cada harness según la configuración.

Es una librería, no un servicio: la API de negocio la usa en el mismo proceso.
"""

from __future__ import annotations

import httpx

from paceron_common.settings import Settings, SettingsError
from paceron_engine.clients import ChatClient, llamacpp_client, openrouter_client, vllm_client

_OPENROUTER_PREFIX = "openrouter:"


class Router:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._transport = transport

    def client_for(self, harness: str) -> ChatClient:
        s = self.settings
        override = s.models_by_harness.get(harness)
        if override is not None:
            if not override.startswith(_OPENROUTER_PREFIX):
                raise SettingsError(
                    f"PACERON_MODEL_{harness.upper()} tiene que ser 'openrouter:<slug>' (vino {override!r})"
                )
            return self._openrouter(override[len(_OPENROUTER_PREFIX):])

        if s.engine == "vllm":
            model = harness if harness in s.adapters else "base"
            return vllm_client(s.engine_url, model, guardrails=s.guardrails, **self._kw())
        if s.engine == "llamacpp":
            lora_id = s.adapters.index(harness) if harness in s.adapters else None
            return llamacpp_client(s.engine_url, lora_id, len(s.adapters), guardrails=s.guardrails, **self._kw())
        if s.engine == "openrouter":
            return self._openrouter(s.openrouter_model)
        raise SettingsError(
            f"PACERON_ENGINE tiene que ser vllm, llamacpp u openrouter (vino {s.engine!r})"
        )

    def teacher_client(self, slug: str) -> ChatClient:
        """Cliente para generar datos con un modelo grande. La Task 17 valida que sea destilable."""
        return self._openrouter(slug)

    def _openrouter(self, slug: str) -> ChatClient:
        if not self.settings.openrouter_key:
            raise SettingsError("Falta OPENROUTER_API_KEY para usar OpenRouter.")
        return openrouter_client(self.settings.openrouter_key, slug, **self._kw())

    def _kw(self) -> dict:
        return {"timeout_s": self.settings.turn_timeout_s, "transport": self._transport}
