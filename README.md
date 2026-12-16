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

Cómo levantar el servicio en Ubuntu (RunPod) o Windows: ver `runbook/`.

Todo dato que aparece en este repo es inventado. Las claves van en variables de entorno o en un `.env` que nunca se commitea.

## Licencia

Apache 2.0.
