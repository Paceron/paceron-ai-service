import torch

from rag_sdft_01.guardrails import GuardrailProcessor

# Vocabulario de juguete: cada id es un pedazo de texto.
VOCAB = ["<thinking>", "x", "</thinking>", "\n", "<tool_call>", "{}", "</tool_call>", "<|im_end|>", " Ronaldo"]


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and VOCAB[i] == "<|im_end|>"))

    def convert_tokens_to_ids(self, t):
        return VOCAB.index(t)

    def encode(self, text, add_special_tokens=False):
        return [VOCAB.index(text)]


def allowed(generated: list[int]) -> set[str]:
    prompt = [3, 3]  # el prompt no cuenta
    proc = GuardrailProcessor(Tok(), stop_ids=[7], prompt_len=len(prompt))
    scores = proc(torch.tensor([prompt + generated]), torch.zeros(1, len(VOCAB)))
    return {VOCAB[i] for i in range(len(VOCAB)) if scores[0, i] > -1e30}


def test_ronaldo_never():
    assert " Ronaldo" not in allowed([0, 1, 2, 3, 4, 5, 6])


def test_inside_thinking_no_tool_call_and_no_end():
    a = allowed([0, 1])
    assert "<tool_call>" not in a and "<|im_end|>" not in a and "</thinking>" in a


def test_inside_tool_call_no_end():
    a = allowed([0, 1, 2, 3, 4, 5])
    assert "<|im_end|>" not in a and "</tool_call>" in a


def test_after_closing_it_can_end():
    assert "<|im_end|>" in allowed([0, 1, 2, 3, 4, 5, 6])
