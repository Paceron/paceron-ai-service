"""Conteo de tokens con el tokenizer de Qwen2.5 (el mismo para el modelo local y el presupuesto)."""

from __future__ import annotations

from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MESSAGE_OVERHEAD = 4  # <|im_start|>, rol, salto de línea y <|im_end|>


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    return Tokenizer.from_file(hf_hub_download(BASE_MODEL, "tokenizer.json"))


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def count_messages(messages: list[dict]) -> int:
    return sum(count_tokens(m["content"]) + MESSAGE_OVERHEAD for m in messages)
