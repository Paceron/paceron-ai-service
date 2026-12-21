"""Clientes de chat estilo OpenAI: vLLM, llama.cpp (llama-server) y OpenRouter.

Los harness solo conocen `ChatClient`; así el mismo agente corre con Qwen local o con
un modelo grande por OpenRouter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from paceron_common.guardrails import BANNED_TEXTS, FORMAT_GBNF
from paceron_common.messages import Message, to_provider

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Sin estos códigos el motor no puede atender: no tiene sentido reintentar el mismo pedido.
_UNAVAILABLE = {401, 402, 403, 429}


class EngineError(Exception):
    def __init__(self, message: str, *, timeout: bool = False, available: bool = True):
        super().__init__(message)
        self.timeout = timeout
        self.available = available


@dataclass(frozen=True)
class Completion:
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float | None
    model: str


class ChatClient(Protocol):
    def complete(
        self, messages: list[Message], *, max_tokens: int, temperature: float, top_p: float = 1.0
    ) -> Completion: ...

    def healthy(self) -> bool: ...


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        extra_body: dict | None = None,
        supports_tool_role: bool = False,
        timeout_s: float = 120,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.extra_body = extra_body or {}
        self.supports_tool_role = supports_tool_role
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(headers=headers, timeout=timeout_s, transport=transport)

    def complete(
        self, messages: list[Message], *, max_tokens: int, temperature: float, top_p: float = 1.0
    ) -> Completion:
        body = {
            "model": self.model,
            "messages": to_provider(messages, self.supports_tool_role),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            **self.extra_body,
        }
        try:
            r = self._http.post(f"{self.base_url}/chat/completions", json=body)
        except httpx.TimeoutException as e:
            raise EngineError(f"Timeout del motor: {e}", timeout=True, available=True) from None
        except httpx.HTTPError as e:
            raise EngineError(f"No se pudo conectar con el motor: {e}", available=False) from None

        if r.status_code >= 500 or r.status_code in _UNAVAILABLE:
            raise EngineError(f"Motor respondió {r.status_code}: {_error_text(r)}", available=False)
        if r.status_code >= 400:
            raise EngineError(f"Pedido rechazado ({r.status_code}): {_error_text(r)}", available=True)

        data = r.json()
        choices = data.get("choices") or []
        if not choices:
            raise EngineError(f"Respuesta sin choices: {_error_text(r)}", available=True)
        usage = data.get("usage") or {}
        cost = usage.get("cost")
        return Completion(
            text=choices[0].get("message", {}).get("content") or "",
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            cost_usd=float(cost) if cost is not None else None,
            model=data.get("model", self.model),
        )

    def healthy(self) -> bool:
        root = self.base_url.removesuffix("/v1")
        try:
            return self._http.get(f"{root}/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False


class _OpenRouterClient(OpenAICompatClient):
    def healthy(self) -> bool:
        # OpenRouter no tiene /health; si está caído lo vemos en el primer pedido.
        return True


def _error_text(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        if isinstance(err, dict):
            return str(err.get("message", err))
        if err:
            return str(err)
    except ValueError:
        pass
    return r.text[:200]


def openrouter_client(key: str, model: str, **kw) -> OpenAICompatClient:
    return _OpenRouterClient(
        OPENROUTER_URL,
        model,
        api_key=key,
        extra_body={
            # Solo proveedores que no guardan ni entrenan con los pedidos.
            "provider": {"data_collection": "deny"},
            # Sin razonamiento extendido: el razonamiento va en <thinking>, corto.
            "reasoning": {"effort": "none"},
        },
        **kw,
    )


# Los motores locales completan lo que no se manda con sus defaults: vLLM toma repetition_penalty (1.05) y
# top_k (20) del generation_config de Qwen y llama.cpp usa los suyos. Se mandan explícitos para que el agente
# genere igual que el entrenamiento (rag_sdft_01.model.sampling_kwargs): sin penalización y sin top_k.
VLLM_SAMPLING = {"repetition_penalty": 1.0, "top_k": 0}
LLAMACPP_SAMPLING = {"repeat_penalty": 1.0, "top_k": 0}


# Guardrails (paceron_common.guardrails): la gramática obliga <thinking> cerrado antes de <tool_call> y
# </tool_call> antes de terminar; " Ronaldo" se prohíbe aparte porque la gramática lo deja pasar adentro del texto.
VLLM_GUARDRAILS = {"structured_outputs": {"grammar": FORMAT_GBNF}, "bad_words": list(BANNED_TEXTS)}
# llama-server acepta texto en logit_bias: [texto, false] prohíbe todos sus tokens.
LLAMACPP_GUARDRAILS = {"grammar": FORMAT_GBNF, "logit_bias": [[t, False] for t in BANNED_TEXTS]}


def vllm_client(url: str, model: str, *, guardrails: bool = True, **kw) -> OpenAICompatClient:
    extra = {**VLLM_SAMPLING, **(VLLM_GUARDRAILS if guardrails else {})}
    return OpenAICompatClient(url, model, extra_body=extra, **kw)


def llamacpp_client(
    url: str, lora_id: int | None, total_loras: int, *, guardrails: bool = True, **kw
) -> OpenAICompatClient:
    """llama-server carga todos los LoRA y elige por pedido cuál prender (scale 1) y cuáles no."""
    loras = [{"id": i, "scale": 1.0 if i == lora_id else 0.0} for i in range(total_loras)]
    extra = {"lora": loras, **LLAMACPP_SAMPLING, **(LLAMACPP_GUARDRAILS if guardrails else {})}
    return OpenAICompatClient(url, "base", extra_body=extra, **kw)
