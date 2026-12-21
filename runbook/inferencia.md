# Inferencia: servir Qwen + LoRA y usarlo desde el servicio

El servicio (`paceron-ai serve`) no carga el modelo: le habla a un **motor** con la API estilo OpenAI.
El router (`paceron_engine.router`) elige el LoRA de cada harness por nombre (vLLM) o por índice
(llama.cpp). Los **guardrails** de formato viajan en cada pedido (`paceron_common.guardrails`):

- nunca « Ronaldo» (Qwen lo pone donde va `<tool_call>` y el SDFT lo refuerza);
- no terminar con `<thinking>` o `<tool_call>` abiertos (obliga a cerrar `</tool_call>`);
- no abrir `<tool_call>` antes de cerrar `</thinking>`.

En vLLM van como gramática (`structured_outputs`) más `bad_words`. En llama.cpp van como `grammar` más
`logit_bias`. `PACERON_GUARDRAILS=0` los apaga para ver el modelo crudo. OpenRouter no los recibe.

## vLLM (Linux con GPU, el camino probado)

vLLM va en un venv aparte, para no pisar el torch del entrenamiento:

```bash
UV_CACHE_DIR=/workspace/.uv-cache UV_LINK_MODE=copy uv venv /root/vllm-venv --python 3.12
uv pip install --python /root/vllm-venv/bin/python vllm
```

Para servir el adapter tal cual lo guarda el entrenamiento (la carpeta PEFT):

```bash
python scripts/levantar_motor.py vllm --vllm /root/vllm-venv/bin/vllm \
    --adapter rag=var/adapters/rag_corrida8_paso12          # --nf4 = base en NF4 como al entrenar
```

El script imprime qué poner en el `.env` del servicio:

```
PACERON_ENGINE=vllm
PACERON_ENGINE_URL=http://127.0.0.1:8099/v1
PACERON_ADAPTERS=rag
```

Para medir un checkpoint tal como corre en producción, se usa el mismo sandbox de la evaluación:

```bash
cd packages/training/experiments/exp_01_rag_sdft
python step_08_sandbox_motor.py --motor vllm --adapter rag [--sin-guardrails] --salida ../../../../var/inferencia/x.jsonl
```

Resultado del paso 12 de corrida_8 en vLLM bf16 (RTX A5000, 2026-12-21), sobre los 13 casos:

| | éxito | sintaxis | herramienta | sección en ≤3 búsquedas | salidas rotas |
|---|---|---|---|---|---|
| con guardrails | **11/13** | 13/13 | 12/13 | 10/11 | 0/25 |
| sin guardrails | 5/13 | 8/13 | 7/13 | 5/11 | 10/25 |

Sin guardrails, en vLLM el modelo abre `<tool_call>` sin haber cerrado `</thinking>` (y a veces no cierra
`</tool_call>`). Con transformers en NF4, el mismo checkpoint daba 10/13. Hipótesis sin verificar: la
diferencia viene de servir el base en bf16 cuando se entrenó sobre NF4. Para salir de dudas, correr
también con `--nf4`. Los dos casos que fallan con guardrails son `cuenta-ajustes` (búsqueda) y el refusal
(close_chat).

## Tope del caché KV (1 GiB)

`levantar_motor.py` limita el caché KV a 1 GiB por defecto (`--kv-gib` para cambiarlo), para dejar la VRAM al modelo, al embedder y al índice. En Qwen2.5-7B cada token ocupa 56 KiB de caché (28 capas × 4 cabezas KV × 128 × K y V × 2 bytes), así que 1 GiB son 18 688 tokens en total, compartidos entre los pedidos en curso.

- **vLLM:** nativo, con `--kv-cache-memory-bytes` (vLLM 0.35). La `--gpu-memory-utilization` deja de decidir el tamaño del caché.
- **llama.cpp:** no tiene tope en bytes, pero su caché es exactamente `-c` tokens; el script rechaza un `--max-model-len` que no entre en el tope.

Con el default de 16 384 tokens de contexto entra un pedido largo a la vez; varios cortos entran juntos.

## GPU o CPU: los tiempos de espera

`/health` dice `device`: `cpu` con llama.cpp (así corremos el modelo sin GPU) y `gpu` con vLLM u OpenRouter.
De ahí sale cuánto se espera un turno, sin variables de entorno:

| | servidor de IA (turno) | backend | front |
|---|---|---|---|
| GPU | 120 s | 150 s | 160 s |
| CPU | 600 s | 660 s | 680 s |

En CPU (Ryzen 5 4600G, Q4_K_M) el prompt se procesa a ~30 tokens/s y se genera a ~4 tokens/s: un turno con
dos búsquedas tardó 1 min 45 s. El backend lee `device` de `/health` (lo cachea un minuto) y se lo pasa al front
al crear o abrir una conversación.

## Respuesta de la API: el thinking

`POST /v1/{harness}/sessions/{id}/messages` devuelve `{status, text, thinking}`: `thinking` son los `<thinking>` del turno, en orden, para que el chat de la app los muestre plegados. El backend de Paceron lo pasa tal cual al front.

## llama.cpp (Windows o Linux, GPU o CPU; armado pero sin probar)

1. Base en GGUF: por ejemplo un Q4_K_M de Qwen2.5-7B-Instruct.
2. LoRA a GGUF con el script del repo de llama.cpp:
   `python scripts/levantar_motor.py convertir --llama-cpp RUTA/llama.cpp --adapter rag=var/adapters/rag_corrida8_paso12 --salida var/gguf/rag.gguf`
3. Servir: `python scripts/levantar_motor.py llamacpp --base-gguf var/gguf/base.gguf --lora-gguf var/gguf/rag.gguf`
   (los LoRA arrancan apagados y cada pedido prende el suyo).

## Subir un adapter a Hugging Face

Lo hace Juan con su cuenta. El token no se pega en el chat ni se commitea.

1. En huggingface.co → Settings → Access Tokens, crear un token con permiso **Write**.
2. Loguearse una vez (pide el token por consola y lo guarda en la caché de HF, fuera del repo):
   `.venv\Scripts\hf.exe auth login`
3. Subir la carpeta del adapter. El repo se crea solo, privado:
   `.venv\Scripts\hf.exe upload <usuario>/paceron-rag-lora var/adapters/rag_corrida8_paso12 . --repo-type model --private --commit-message "rag: corrida_8 paso 12"`
4. Para otro checkpoint, el mismo comando con otra carpeta. Cada subida es un commit, y el `--revision`
   o un tag de git de HF sirven para marcar versiones.

Desde el pod, vLLM lo puede bajar directo: `--adapter rag=<usuario>/paceron-rag-lora` funciona si el pod
tiene `HF_TOKEN` en el entorno (repo privado). La carpeta trae `adapter_config.json`,
`adapter_model.safetensors` (165 MB, LoRA r16 en fp32), el tokenizer y `sdft_config.json` con la
configuración del entrenamiento (sin secretos).
