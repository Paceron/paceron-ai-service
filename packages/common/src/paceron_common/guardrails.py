"""Guardrails de generación: lo que el modelo local no puede escribir aunque lo prefiera.

Pedido de Juan (2026-12-21), a partir de los errores de formato del sandbox:
1. Nunca " Ronaldo": Qwen2.5 lo pone donde va <tool_call> y el SDFT lo refuerza (en corrida_8, desde el paso
   24 explica casi todas las salidas que no parsean).
2. No terminar (EOS) con un <tool_call> abierto: tiene que cerrarlo con </tool_call>.
3. No abrir <tool_call> antes de cerrar <thinking>.
(Y, por lo mismo que 2, tampoco terminar antes de cerrar <thinking>.)

Una sola definición, tres formas de aplicarla:
- `blocked(texto)`: para generate de transformers (sandbox y playground), token por token.
- `FORMAT_GBNF`: gramática para llama.cpp y vLLM (xgrammar); la estructura implica 2 y 3.
- `FORMAT_REGEX`: la misma estructura como regex (tests y motores que solo aceptan regex).
`BANNED_TEXTS` va aparte (logit_bias / bad_words), porque la gramática deja escribir " Ronaldo" adentro
del <thinking> o del JSON.
"""

from __future__ import annotations

BANNED_TEXTS: tuple[str, ...] = (" Ronaldo",)

THINK_OPEN, THINK_CLOSE = "<thinking>", "</thinking>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"

# Adentro del <thinking> y del JSON no puede aparecer "<": así no se abre un <tool_call> antes de tiempo.
_TEXT = "[^<]"
_SPACE = "[ \\t\\n]"

FORMAT_GBNF = (
    f'root ::= "{THINK_OPEN}" {_TEXT}+ "{THINK_CLOSE}" sp "{TOOL_OPEN}" sp "{{" {_TEXT}* "}}" sp "{TOOL_CLOSE}"\n'
    f"sp ::= {_SPACE}*\n"
)

FORMAT_REGEX = (
    f"{THINK_OPEN}{_TEXT}+{THINK_CLOSE}{_SPACE}*{TOOL_OPEN}{_SPACE}*\\{{{_TEXT}*\\}}{_SPACE}*{TOOL_CLOSE}"
)


def blocked(generated: str) -> set[str]:
    """Qué no se puede generar después de `generated`: "eos" (terminar) y/o "tool_open" (abrir <tool_call>)."""
    if THINK_CLOSE not in generated:
        return {"eos", "tool_open"}
    after = generated.split(THINK_CLOSE, 1)[1]
    if TOOL_OPEN not in after or after.count(TOOL_OPEN) > after.count(TOOL_CLOSE):
        return {"eos"}
    return set()
