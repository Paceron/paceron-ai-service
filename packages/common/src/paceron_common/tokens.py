"""Conteo de tokens con el tokenizer de Qwen2.5 (el mismo para el modelo local y el presupuesto)."""

from __future__ import annotations

from functools import lru_cache

from huggingface_hub import hf_hub_download, try_to_load_from_cache
from tokenizers import Tokenizer

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MESSAGE_OVERHEAD = 4  # <|im_start|>, rol, salto de línea y <|im_end|>


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    # Si ya está en caché no consulta a Hugging Face (sirve offline y arranca más rápido).
    cached = try_to_load_from_cache(BASE_MODEL, "tokenizer.json")
    path = cached if isinstance(cached, str) else hf_hub_download(BASE_MODEL, "tokenizer.json")
    return Tokenizer.from_file(path)


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def count_messages(messages: list[dict]) -> int:
    return sum(count_tokens(m["content"]) + MESSAGE_OVERHEAD for m in messages)
