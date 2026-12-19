# paceron-ai-service

Monorepo de IA de Paceron. Tiene tres partes:

- **Entrenamiento** (`packages/training`): escenarios de prueba, generación de trazas con un modelo grande destilable, pistas, filtro, dataset y fine-tuning por autodestilación (SDFT) con LoRA sobre Qwen2.5-7B-Instruct.
- **Inferencia** (`packages/engine`): elige el motor según el hardware (vLLM en Linux, llama.cpp en Windows, o pasamanos a OpenRouter), descarga los adapters de Hugging Face y lo levanta.
- **Harness + API** (`packages/harness`): agentes independientes del modelo. Este primer plan trae el de consultas sobre cómo usar la app (RAG); después vienen el de consultas SQL sobre equipos y el de planes de entrenamiento.

`packages/common` tiene lo compartido: formato de salida del modelo, mensajes, trazas, tokens y settings.

## Desarrollo

```bash
uv sync --all-packages
uv run pytest
```

Entrenar en RunPod (todo en `/workspace`) y mirar el entrenamiento desde la PC con el monitor:
ver [`runbook/runpod-entrenamiento.md`](runbook/runpod-entrenamiento.md). La página del monitor está en
[`apps/training-monitor/`](apps/training-monitor/).

### Corpus del RAG

La documentación de uso de la app está en `corpus/rag/` (un `<paceron>`, áreas `<area>` y secciones `<section>` con rol `runner`, `trainer` o `both`).

```bash
uv run paceron-ai corpus validate                     # estructura y límites de tokens
uv run paceron-ai corpus coverage --front ../paceron-frontend   # pantallas sin sección
uv run pytest -m slow packages/harness/tests/test_retrieval_corpus.py   # hit@3 con BGE-M3
```

### Pantalla de debug

Con `PACERON_DEBUG_UI=1` en el `.env`, `uv run paceron-ai serve` sirve `http://127.0.0.1:8100/debug`: un chat con usuario y roles a elección, la traza completa de cada turno (contexto, thinking, herramientas y documentos recuperados) y un buscador que muestra los puntajes del índice híbrido. Los tokens se cargan en la página y quedan solo en esa pestaña. Es para desarrollo: nunca activarla en producción.

Todo dato que aparece en este repo es inventado. Las claves van en variables de entorno o en un `.env` que nunca se commitea.

## Licencia

Apache 2.0.
