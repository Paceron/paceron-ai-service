# Monitor de entrenamiento

Página local (HTML + JS, sin dependencias) para mirar y lanzar los entrenamientos que corren en el pod.
Habla con la API de `packages/training/experiments/exp_01_rag_sdft/step_07_monitor.py`.

- **Progreso en vivo:** barra, paso, evaluaciones, cuánto lleva y cuánto falta, s/paso; también para grillas.
- **Interpretabilidad:** cuánto aporta la KL forward y la reverse a la pérdida en cada paso, KL forward vs
  reverse (pasos y evaluaciones), y el desglose por segmento del mensaje. El explorador de tokens abre el
  `report.html` de la corrida.
- **Descargar JSON:** config, metadatos, pasos, evaluaciones, sandbox y todos los textos generados y
  evaluados con sus métricas por token.
- **Lanzar:** una corrida o una grilla, con los hiperparámetros que quieras (los valida la API con el mismo
  `load_config` del entrenamiento).

## Cómo se usa

Ver [`runbook/runpod-entrenamiento.md`](../../runbook/runpod-entrenamiento.md): API en el pod, túnel SSH, y
después abrir `index.html` (doble clic, o `python -m http.server 8300 -d apps/training-monitor`).

El token se pega en la página y queda solo en la pestaña (sessionStorage). Nunca se escribe en un archivo.
