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
- **Sandbox de prompts:** elegir un dato de prueba (ejercicios apartados y de entrenamiento, y casos del
  sandbox) con buscador y filtros, editar todos sus mensajes (system prompt, user, assistant, tool) y
  generar el próximo mensaje con Qwen en el pod: base 4-bit o con el LoRA de alguna corrida. Se elige
  temperatura, top_p, semilla, tope de tokens, penalización por repetición y top_k del muestreo. En cada
  lanzamiento se ve si el agente aceptaría la salida, y al tocar un token aparecen las 10 opciones que tenía
  el modelo: la probabilidad del modelo y la final, después de penalización y muestreo. Los lanzamientos se
  descargan en JSON.
  - **Memoria:** la API tiene una sola copia del backbone; los LoRA se cargan una vez cada uno sobre esa
    copia. No se carga si hay un entrenamiento corriendo, y se libera sola al lanzar una corrida o una grilla.
  - Por defecto, sin penalización por repetición y sin top_k, como el entrenamiento y el agente. El
    `generation_config` de Qwen trae `repetition_penalty` 1.05 y `top_k=20`; se pueden poner a mano para comparar.

## Cómo se usa

Ver [`runbook/runpod-entrenamiento.md`](../../runbook/runpod-entrenamiento.md): API en el pod, túnel SSH, y
después abrir `index.html` (doble clic, o `python -m http.server 8300 -d apps/training-monitor`).

El token se pega en la página y queda solo en la pestaña (sessionStorage). Nunca se escribe en un archivo.
