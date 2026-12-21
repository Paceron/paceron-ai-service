"""Comandos para levantar el motor local: vLLM (Linux con GPU) o llama.cpp (llama-server, también Windows).

Los dos sirven Qwen2.5-7B-Instruct como "base" y un LoRA por harness, con la API estilo OpenAI que usan
`paceron_engine.clients`; el router elige el LoRA por nombre (vLLM) o por índice (llama.cpp). Los guardrails
de formato no se configuran acá: viajan en cada pedido (paceron_common.guardrails).

- vLLM lee el adapter tal cual lo guarda el entrenamiento (carpeta PEFT con adapter_model.safetensors).
- llama.cpp necesita el base en GGUF y cada LoRA convertido a GGUF con convert_lora_to_gguf.py.

El caché KV tiene un tope (1 GiB por defecto) para dejar la VRAM al modelo, al embedder y al índice. vLLM lo toma
en bytes (--kv-cache-memory-bytes); llama.cpp no tiene tope en bytes, pero su caché es exactamente -c tokens, así
que el contexto se valida contra el mismo presupuesto.
"""

from __future__ import annotations

from pathlib import Path

from paceron_common.tokens import BASE_MODEL

GIB = 1024**3
# Qwen2.5-7B: 28 capas x 4 cabezas KV x 128 de dimensión x 2 (K y V) x 2 bytes (bf16/f16).
KV_BYTES_PER_TOKEN = 28 * 4 * 128 * 2 * 2
DEFAULT_KV_CACHE_BYTES = GIB


def kv_tokens(kv_cache_bytes: int) -> int:
    """Cuántos tokens entran en el caché KV, redondeado para abajo a bloques de 256."""
    return kv_cache_bytes // KV_BYTES_PER_TOKEN // 256 * 256


def _check_fits(tokens: int, kv_cache_bytes: int) -> None:
    if tokens > kv_tokens(kv_cache_bytes):
        raise ValueError(
            f"Un contexto de {tokens} tokens no entra en {kv_cache_bytes / GIB:.2f} GiB de caché KV "
            f"(entran {kv_tokens(kv_cache_bytes)}). Bajá el contexto o subí el tope."
        )


def parse_adapters(items: list[str]) -> dict[str, Path]:
    """["rag=var/adapters/rag", ...] → {"rag": Path(...)} en el mismo orden (llama.cpp elige por índice)."""
    out: dict[str, Path] = {}
    for item in items:
        name, sep, path = item.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name or not path:
            raise ValueError(f"Adapter {item!r}: tiene que ser nombre=carpeta")
        if name in out:
            raise ValueError(f"Adapter {name!r} repetido")
        out[name] = Path(path)
    return out


def vllm_command(
    adapters: dict[str, Path],
    *,
    port: int,
    max_model_len: int,
    lora_rank: int = 16,
    quantization: str | None = None,
    gpu_memory_utilization: float = 0.85,
    host: str = "127.0.0.1",
    base_model: str = BASE_MODEL,
    kv_cache_bytes: int = DEFAULT_KV_CACHE_BYTES,
) -> list[str]:
    """`quantization="bitsandbytes"` sirve el base en NF4 como en el entrenamiento (más lento, menos VRAM);
    sin quantization va en bf16 (~15 GB para el 7B)."""
    _check_fits(max_model_len, kv_cache_bytes)
    cmd = ["vllm", "serve", base_model, "--served-model-name", "base", "--host", host, "--port", str(port),
           "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_memory_utilization),
           "--kv-cache-memory-bytes", str(kv_cache_bytes)]
    if quantization:
        cmd += ["--quantization", quantization]
    if adapters:
        cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--max-loras", str(len(adapters)),
                "--lora-modules", *[f"{name}={path}" for name, path in adapters.items()]]
    return cmd


def llamacpp_command(
    server: str, base_gguf: Path, lora_ggufs: list[Path], *, port: int, ctx: int, host: str = "127.0.0.1",
    gpu_layers: int = 99, kv_cache_bytes: int = DEFAULT_KV_CACHE_BYTES,
) -> list[str]:
    """`ctx` es el caché KV total de llama-server (compartido entre slots), así que tiene que entrar en el tope."""
    _check_fits(ctx, kv_cache_bytes)
    cmd = [server, "-m", str(base_gguf), "--alias", "base", "--host", host, "--port", str(port), "-c", str(ctx),
           "-ngl", str(gpu_layers)]
    for lora in lora_ggufs:
        cmd += ["--lora", str(lora)]
    if lora_ggufs:
        cmd.append("--lora-init-without-apply")
    return cmd


def convert_lora_command(python: str, llama_cpp_dir: Path, adapter_dir: Path, out_gguf: Path,
                         base_model: str = BASE_MODEL) -> list[str]:
    return [python, str(llama_cpp_dir / "convert_lora_to_gguf.py"), "--outfile", str(out_gguf), "--outtype", "f16",
            "--base-model-id", base_model, str(adapter_dir)]
