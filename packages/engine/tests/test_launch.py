from pathlib import Path

import pytest

from paceron_engine.launch import (
    GIB,
    KV_BYTES_PER_TOKEN,
    convert_lora_command,
    kv_tokens,
    llamacpp_command,
    parse_adapters,
    vllm_command,
)


def test_parse_adapters_keeps_order():
    assert parse_adapters(["rag=var/a", "sql=var/b"]) == {"rag": Path("var/a"), "sql": Path("var/b")}


@pytest.mark.parametrize("bad", [["rag"], ["=x"], ["rag=a", "rag=b"]])
def test_parse_adapters_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_adapters(bad)


def test_vllm_serves_the_base_and_each_lora_by_name():
    cmd = vllm_command({"rag": Path("var/adapters/rag")}, port=8099, max_model_len=16384, lora_rank=16)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct"]
    assert cmd[cmd.index("--served-model-name") + 1] == "base"
    assert cmd[cmd.index("--lora-modules") + 1] == f"rag={Path('var/adapters/rag')}"
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    assert cmd[cmd.index("--port") + 1] == "8099" and cmd[cmd.index("--max-model-len") + 1] == "16384"
    assert "--enable-lora" in cmd and "--quantization" not in cmd


def test_vllm_nf4_like_the_training():
    cmd = vllm_command({}, port=8099, max_model_len=8192, quantization="bitsandbytes")
    assert cmd[cmd.index("--quantization") + 1] == "bitsandbytes"
    assert "--enable-lora" not in cmd


def test_llamacpp_loads_every_lora_turned_off():
    cmd = llamacpp_command("llama-server", Path("m/base.gguf"), [Path("m/rag.gguf")], port=8099, ctx=16384)
    assert cmd[0] == "llama-server" and cmd[cmd.index("-m") + 1] == str(Path("m/base.gguf"))
    assert cmd[cmd.index("--lora") + 1] == str(Path("m/rag.gguf"))
    # Apagados al arrancar: cada pedido prende el suyo (paceron_engine.clients.llamacpp_client).
    assert "--lora-init-without-apply" in cmd
    assert cmd[cmd.index("--alias") + 1] == "base"


def test_convert_lora_uses_the_base_model_id():
    cmd = convert_lora_command("python", Path("llama.cpp"), Path("var/adapters/rag"), Path("m/rag.gguf"))
    assert cmd[1] == str(Path("llama.cpp") / "convert_lora_to_gguf.py")
    assert cmd[cmd.index("--base-model-id") + 1] == "Qwen/Qwen2.5-7B-Instruct"
    assert cmd[cmd.index("--outfile") + 1] == str(Path("m/rag.gguf")) and cmd[-1] == str(Path("var/adapters/rag"))


def test_kv_cache_budget_in_tokens():
    # Qwen2.5-7B: 28 capas x 4 cabezas KV x 128 x 2 (K y V) x 2 bytes = 56 KiB por token.
    assert KV_BYTES_PER_TOKEN == 57344
    assert kv_tokens(GIB) == 18688  # 18724 redondeado para abajo a múltiplo de 256


def test_vllm_caps_the_kv_cache_at_one_gib_by_default():
    cmd = vllm_command({}, port=8099, max_model_len=16384)
    assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == str(GIB)


def test_vllm_refuses_a_context_that_does_not_fit_in_the_kv_cache():
    with pytest.raises(ValueError, match="KV"):
        vllm_command({}, port=8099, max_model_len=32768)


def test_llamacpp_context_comes_from_the_kv_budget():
    # llama.cpp no tiene tope en bytes: el -c fija el caché KV entero (f16), así que se calcula del presupuesto.
    cmd = llamacpp_command("llama-server", Path("m/base.gguf"), [], port=8099, ctx=16384)
    assert cmd[cmd.index("-c") + 1] == "16384"
    with pytest.raises(ValueError, match="KV"):
        llamacpp_command("llama-server", Path("m/base.gguf"), [], port=8099, ctx=20000)
