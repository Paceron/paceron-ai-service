"""Texto de cada token y a qué parte del mensaje pertenece (para pesar la pérdida y para analizar la KL).

Segmentos:
- thinking: el contenido de <thinking>…</thinking> (sin los tags).
- tool_name: el valor de "name" dentro del <tool_call>.
- argument: los valores de los argumentos (query, text, message, close_chat).
- tool_call_syntax: el resto del <tool_call> (tags, llaves, claves JSON, comillas).
- other: todo lo demás (tags de thinking, espacios entre bloques, <|im_end|>).
"""

from __future__ import annotations

import re
from collections import Counter

_THINKING = re.compile(r"<thinking>(.*?)</thinking>", re.S)
_TOOL_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_NAME = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_STRING_ARG = re.compile(r'"(?:query|text|message)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_BOOL_ARG = re.compile(r'"close_chat"\s*:\s*(true|false)')


def _bytes_to_unicode() -> dict[int, str]:
    """Tabla byte -> carácter del BPE a nivel byte (GPT-2), la misma que usa el tokenizer de Qwen2."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}


def token_bytes(tokenizer, ids: list[int]) -> list[bytes]:
    """Bytes exactos de cada token: concatenados dan el texto decodificado, sin desfasajes."""
    special = set(tokenizer.all_special_ids)
    special.update(tokenizer.added_tokens_decoder.keys() if hasattr(tokenizer, "added_tokens_decoder") else [])
    out = []
    for i, tok in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        if i in special or tok is None or any(ch not in _BYTE_DECODER for ch in tok):
            out.append((tok or "").encode("utf-8"))
        else:
            out.append(bytes(_BYTE_DECODER[ch] for ch in tok))
    return out


def token_texts(pieces: list[bytes]) -> list[str]:
    """Texto visible de cada token (un carácter partido en dos tokens se ve como �)."""
    return [p.decode("utf-8", errors="replace") for p in pieces]


def char_labels(text: str) -> list[str]:
    labels = ["other"] * len(text)

    def mark(start: int, end: int, label: str) -> None:
        for k in range(start, end):
            labels[k] = label

    for m in _THINKING.finditer(text):
        mark(m.start(1), m.end(1), "thinking")
    for m in _TOOL_CALL.finditer(text):
        mark(m.start(), m.end(), "tool_call_syntax")
        block = m.group(0)
        for n in _NAME.finditer(block):
            mark(m.start() + n.start(1), m.start() + n.end(1), "tool_name")
        for a in list(_STRING_ARG.finditer(block)) + list(_BOOL_ARG.finditer(block)):
            mark(m.start() + a.start(1), m.start() + a.end(1), "argument")
    return labels


def segment_tokens(pieces: list[bytes]) -> list[str]:
    """Segmento de cada token: el que más bytes del token ocupa."""
    full = b"".join(pieces)
    text = full.decode("utf-8", errors="replace")
    labels = char_labels(text)
    byte_labels: list[str] = []
    for ch, lab in zip(text, labels):
        byte_labels.extend([lab] * len(ch.encode("utf-8", errors="replace")))
    # Si hubo reemplazos (bytes inválidos), las longitudes pueden no coincidir: se rellena con "other".
    byte_labels.extend(["other"] * (len(full) - len(byte_labels)))
    out, pos = [], 0
    for p in pieces:
        span = byte_labels[pos:pos + len(p)]
        pos += len(p)
        out.append(Counter(span).most_common(1)[0][0] if span else "other")
    return out
