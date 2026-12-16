"""Mensajes de chat y adaptación a proveedores que no tienen el rol `tool`."""

from __future__ import annotations

Message = dict  # {"role": "system"|"user"|"assistant"|"tool", "content": str}


def wrap_tool_result(text: str) -> str:
    return f"<tool_response>\n{text}\n</tool_response>"


def to_provider(messages: list[Message], supports_tool_role: bool) -> list[Message]:
    """Copia los mensajes; si el proveedor no soporta `tool`, lo manda como `user` envuelto."""
    out: list[Message] = []
    for m in messages:
        if m["role"] == "tool" and not supports_tool_role:
            out.append({"role": "user", "content": wrap_tool_result(m["content"])})
        else:
            out.append(dict(m))
    return out
