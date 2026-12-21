"""Guardrails de paceron_common.guardrails como LogitsProcessor de transformers (sandbox y playground).

En producción los aplica el motor (gramática en vLLM / llama.cpp); acá se aplican token por token mirando
el texto generado hasta ahora, con las mismas reglas: nunca " Ronaldo", no terminar con <thinking> o
<tool_call> abiertos y no abrir <tool_call> antes de cerrar <thinking>.
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor

from paceron_common.guardrails import BANNED_TEXTS, TOOL_OPEN, blocked


class GuardrailProcessor(LogitsProcessor):
    def __init__(self, tokenizer, stop_ids: list[int], prompt_len: int):
        self.tok, self.prompt_len = tokenizer, prompt_len
        self.stop_ids = list(stop_ids)
        self.tool_open = [tokenizer.convert_tokens_to_ids(TOOL_OPEN)]
        self.banned = sorted({i for t in BANNED_TEXTS for i in tokenizer.encode(t, add_special_tokens=False)[:1]})

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = scores.clone()
        scores[:, self.banned] = -float("inf")
        for row in range(input_ids.shape[0]):
            rules = blocked(self.tok.decode(input_ids[row, self.prompt_len:].tolist(), skip_special_tokens=True))
            if "eos" in rules:
                scores[row, self.stop_ids] = -float("inf")
            if "tool_open" in rules:
                scores[row, self.tool_open] = -float("inf")
        return scores
