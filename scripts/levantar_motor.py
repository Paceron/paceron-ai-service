"""Levanta el motor de inferencia local con Qwen2.5-7B-Instruct y los LoRA de cada harness.

vLLM (Linux con GPU), con el adapter tal cual lo guarda el entrenamiento:
    python scripts/levantar_motor.py vllm --adapter rag=var/adapters/rag_corrida8_paso12 [--nf4]

llama.cpp (Windows o Linux, con GPU o CPU): base y LoRA en GGUF. Para convertir el LoRA:
    python scripts/levantar_motor.py convertir --llama-cpp RUTA/llama.cpp --adapter rag=var/adapters/... \
        --salida var/gguf/rag.gguf
y para servir:
    python scripts/levantar_motor.py llamacpp --base-gguf var/gguf/qwen2.5-7b-instruct-q4_k_m.gguf \
        --lora-gguf var/gguf/rag.gguf

Con --solo-mostrar imprime el comando y no lo corre. Al final muestra qué poner en el .env del servicio.
Los guardrails van en cada pedido (paceron_common.guardrails); PACERON_GUARDRAILS=0 los apaga.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from paceron_common.settings import generation_limits
from paceron_engine.launch import GIB, convert_lora_command, llamacpp_command, parse_adapters, vllm_command


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motor", choices=["vllm", "llamacpp", "convertir"])
    ap.add_argument("--adapter", action="append", default=[], help="nombre=carpeta del adapter PEFT (repetible)")
    ap.add_argument("--puerto", type=int, default=8099)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--max-model-len", type=int, default=generation_limits()[0])
    ap.add_argument("--kv-gib", type=float, default=1.0, help="tope del caché KV en GiB (default 1)")
    ap.add_argument("--solo-mostrar", action="store_true")
    v = ap.add_argument_group("vLLM")
    v.add_argument("--vllm", default="vllm", help="ejecutable de vLLM (p. ej. /root/vllm-venv/bin/vllm)")
    v.add_argument("--nf4", action="store_true", help="base en NF4 (bitsandbytes) como en el entrenamiento")
    v.add_argument("--lora-rank", type=int, default=16)
    v.add_argument("--gpu-mem", type=float, default=0.85)
    lc = ap.add_argument_group("llama.cpp")
    lc.add_argument("--llama-server", default="llama-server")
    lc.add_argument("--base-gguf")
    lc.add_argument("--lora-gguf", action="append", default=[], help="en el mismo orden que PACERON_ADAPTERS")
    lc.add_argument("--llama-cpp", help="carpeta del repo de llama.cpp (para convertir)")
    lc.add_argument("--salida", help="GGUF de salida al convertir")
    args = ap.parse_args()

    adapters = parse_adapters(args.adapter)
    if args.motor == "vllm":
        cmd = vllm_command(adapters, port=args.puerto, max_model_len=args.max_model_len, lora_rank=args.lora_rank,
                           quantization="bitsandbytes" if args.nf4 else None, gpu_memory_utilization=args.gpu_mem,
                           host=args.host, kv_cache_bytes=int(args.kv_gib * GIB))
        cmd[0] = args.vllm
        names = list(adapters)
    elif args.motor == "llamacpp":
        if not args.base_gguf:
            ap.error("llamacpp necesita --base-gguf")
        cmd = llamacpp_command(args.llama_server, Path(args.base_gguf), [Path(p) for p in args.lora_gguf],
                               port=args.puerto, ctx=args.max_model_len, host=args.host,
                               kv_cache_bytes=int(args.kv_gib * GIB))
        names = [Path(p).stem for p in args.lora_gguf]
    else:
        if not (args.llama_cpp and args.salida and len(adapters) == 1):
            ap.error("convertir necesita --llama-cpp, --salida y un solo --adapter")
        cmd = convert_lora_command(sys.executable, Path(args.llama_cpp), next(iter(adapters.values())), Path(args.salida))
        names = []

    print("$ " + shlex.join(cmd), flush=True)
    if args.motor != "convertir":
        print(f"\nEn el .env del servicio:\n  PACERON_ENGINE={args.motor}\n"
              f"  PACERON_ENGINE_URL=http://{args.host}:{args.puerto}/v1\n  PACERON_ADAPTERS={','.join(names)}\n",
              flush=True)
    if not args.solo_mostrar:
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
