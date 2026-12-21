# exp-01 · RAG · SDFT con LoRA-FA

Entrena a Qwen2.5-7B-Instruct (4-bit NF4) para el harness RAG con **Self-Distillation Fine-Tuning**
on-policy, a partir de las trazas de DeepSeek (`var/dataset/rag_ejercicios.jsonl`, que arma
`scripts/armar_dataset.py`). Está basado en el exp-01 de
[UTN-LIS/self-distillation-fine-tuning-lora-experiments](https://github.com/UTN-LIS/self-distillation-fine-tuning-lora-experiments/tree/main/exp-01).

La carpeta es autocontenida: no comparte código con otros entrenamientos. Usa solo el harness del
monorepo, para que el modelo se evalúe con el mismo agente, índice y formato que en producción.

## La idea

Un backbone congelado tiene dos adapters LoRA sobre los mismos pesos:

- **student** (`default`): se entrena por gradiente y nunca ve la demostración.
- **teacher**: es una EMA del student. Ve la demostración de DeepSeek de ese mismo ejercicio.

Cada mensaje de DeepSeek (thinking + tool_call) es un ejercicio. El **prefijo** es el system
prompt más la conversación hasta ese punto, y la **demostración** es ese mensaje. Cada paso hace
esto:

1. El student genera un mensaje viendo solo el prefijo, con sampling a T=0,7 y top-p 0,9.
2. Esos mismos tokens se puntúan dos veces: con el student (con gradiente) y con el teacher (sin
   gradiente), que además ve la demostración.
3. La pérdida se calcula por token y se promedia con pesos por segmento. Por defecto es la **KL
   simétrica**: mitad KL(teacher ‖ student) y mitad KL(student ‖ teacher) (ver «La pérdida»).
4. Se aplica el paso del optimizador sobre las B del student y después se actualiza la EMA del
   teacher.

Con LoRA-FA (la A queda congelada) la EMA es exacta: EMA(B·A) = EMA(B)·A.

### La pérdida

`loss` en la config elige la divergencia y `loss_mix` la mezcla, de 0 (se porta como la forward:
cubre) a 1 (como la reverse: elige):

| `loss` | Qué calcula | Cuándo |
|---|---|---|
| `forward` | KL(teacher ‖ student). La del exp-01. | Castiga que el student se olvide de una opción del teacher. |
| `reverse` | KL(student ‖ teacher). | Castiga que el student diga algo que el teacher no diría. Sola no recupera opciones olvidadas. |
| `mixed` | (1 − loss_mix)·forward + loss_mix·reverse. **Por defecto, con 0,5: la KL simétrica.** | Las dos cosas a la vez. No tiene techo: el recorte del gradiente amortigua los picos. |
| `jsd` | Jensen-Shannon generalizada de GKD, con β = loss_mix. | Acotada (≤ ln 2), la más estable; empuja poco cuando el student está lejos. |

Cada registro guarda cuánto aporta cada término (`loss_parts`: en `mixed`, el aporte de la forward
y el de la reverse, que suman la pérdida), y también por segmento. Las dos KL se registran siempre,
se use la que se use.

## Pasos

Todos se corren desde la raíz del repo.

| Paso | Qué hace | Dónde |
|---|---|---|
| `step_01_prepare_data.py` | Separa entrenamiento y evaluación por traza, estratificado por fuente (nunca parte una conversación). Arma los casos del sandbox y mide los largos en tokens. | cualquier máquina (solo baja el tokenizer) |
| `step_02_smoke.py` | Pruebas fail-fast: adapters, LoRA-FA, que el teacher vea la demo, 2 pasos reales, evaluación de punta a punta, registros y reporte. | la GPU donde se va a entrenar |
| `step_03_train.py` | El entrenamiento. Evalúa en el paso 0 (modelo base), cada `eval_every` pasos y al final. | GPU |
| `step_04_report.py` | Rearma el `report.html` de una corrida. | cualquier máquina |
| `step_05_grid.py` | Grid search: una corrida de `step_03` por combinación de [`grid.yaml`](grid.yaml), de a varias a la vez en la misma GPU, y un `grid_report.html` para compararlas. | GPU |
| `step_06_progress.py` | Barras de progreso de una corrida o de una grilla entera (avance, s/paso, cuánto falta). Refresca cada 10 s; `--once` muestra una vez. | donde corre el entrenamiento |
| `step_07_monitor.py` | API del monitor: progreso en vivo, lanzar corridas y grillas, curvas de la pérdida y descargas. Escucha en 127.0.0.1; se usa con un túnel SSH y la página `apps/training-monitor/`. | pod |

Cualquier hiperparámetro se pisa con `--set clave=valor`, por ejemplo
`--set steps=128 --set segment_weights.thinking=0`. Los valores por defecto están en
[`config.yaml`](config.yaml) y salen de la mejor corrida del exp-01: r=16, α=32, 64 pasos × 2
ejercicios, lr 2e-4 y EMA 0,997.

### En esta máquina (sin GPU)

```powershell
python -m uv run python packages/training/experiments/exp_01_rag_sdft/step_01_prepare_data.py
```

```powershell
python -m uv run python packages/training/experiments/exp_01_rag_sdft/step_02_smoke.py --config packages/training/experiments/exp_01_rag_sdft/config_cpu_smoke.yaml --smoke-max-new-tokens 48
```

`config_cpu_smoke.yaml` corre el mismo pipeline con Qwen2.5-0.5B en CPU. Sirve para probar el
código, no para sacar conclusiones. Necesita `peft` y `accelerate` en el entorno:

```powershell
python -m uv pip install --python .venv peft accelerate
```

### En RunPod

El paso a paso completo (todo en `/workspace`, lanzar en segundo plano, monitor con túnel SSH) está en
[`runbook/runpod-entrenamiento.md`](../../../../runbook/runpod-entrenamiento.md).

**GPU:** conviene una de 24 GB o más. La generación llega hasta 1024 tokens y los logits de 1024
posiciones × 152 mil tokens del vocabulario ocupan unos 600 MB por tensor; el entrenamiento
necesita varios a la vez. El exp-01 corrió en una A40 de 48 GB y su pico fue de 8,9 GB, pero con
salidas de 400 tokens.

```bash
git clone https://github.com/Paceron/paceron-ai-service && cd paceron-ai-service
pip install uv && uv sync --all-packages --extra gpu
# Los datos no están en git: copiarlos desde la máquina local
#   var/dataset/rag_ejercicios.jsonl
#   var/preguntas/preguntas.jsonl
#   var/escenarios/refusals.json
#   var/escenarios/no_documentadas.json
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_01_prepare_data.py
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_02_smoke.py
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_03_train.py --set run_name=r16-c64
```

`uv sync --all-packages --extra gpu` instala las mismas versiones del `uv.lock` con las que se
probó el código: torch 2.15, transformers 5.27.1, peft 0.22.0, accelerate 1.16.0 y bitsandbytes
0.51.0. El índice BGE-M3 del sandbox se construye la primera vez y queda en `~/.cache/paceron-ai`.

## Grid search

[`grid.yaml`](grid.yaml) define la grilla: 32 pasos, EMA en {0,957 · 0,99 · 0,997} y learning rate
en {1e-5 · 1e-4 · 2e-4}, o sea 9 corridas. Cada combinación es una corrida normal de `step_03`
con `--set`, así que todo lo del resto de este README vale igual para cada una.

```bash
# ver qué se lanzaría, sin cargar nada
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_05_grid.py --dry-run
# lanzar de a 3 en la misma GPU
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_05_grid.py --parallel 3
# retomar una grilla cortada (saltea las terminadas; las cortadas se renombran, no se borran)
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_05_grid.py --resume grid-AAAAMMDD-HHMMSS
```

Queda todo en `var/trainings/exp_01_rag_sdft/runs/<grilla>/`: una carpeta por corrida (con su
`report.html` de siempre), `logs/<corrida>.log` con la consola de cada una, `grid.json` con el plan
y `grid_report.html`. Ese reporte tiene un mapa de calor ema × lr para la métrica que elijas
(éxito del sandbox, sección en ≤3 búsquedas, herramienta, close_chat, sintaxis, KL de evaluación,
drift) y la tabla completa con el enlace al reporte de cada corrida. Se rearma cada vez que
termina una corrida.

Detalles que cuidan la comparación y la VRAM:

- **Misma semilla en todas:** recorren los ejercicios en el mismo orden, así la diferencia sale de
  los hiperparámetros.
- **El paso 0 se evalúa una vez:** en el paso 0 el student es el modelo base y la evaluación es
  greedy, así que da igual en las 9. La hace solo la primera corrida (`eval_at_start`).
- **El embedder del sandbox va en CPU** (`common.embedder_device: cpu`): son unos 2 GB menos de
  VRAM por corrida, y embeber una consulta corta en CPU es rápido. El índice se calcula una sola
  vez antes de lanzar, para que las corridas no escriban la misma caché a la vez.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** en cada proceso, para que la memoria
  fragmentada de uno no le quite lugar a los otros.
- **Cada corrida va a su ritmo:** no hay sincronización entre procesos. Una puede estar evaluando
  en el sandbox mientras otra entrena, y apenas termina una arranca la siguiente de la cola.
- **Arranques escalonados** (`stagger_seconds: 60`): cargar el modelo es el pico de RAM de cada
  proceso, así que no arrancan todos en el mismo segundo.

### Desde el monitor

En **Lanzar → Grilla**:

- Lo que varía va en la lista (`clave: valor1, valor2, …`). Todo lo demás son campos fijos, los
  mismos de "Una corrida" (pérdida, mezcla, temperatura, top-p, …). Los campos que varían en la
  grilla quedan deshabilitados.
- **Basar en** llena los campos con la configuración de una corrida. Por defecto usa la última
  terminada. Está también en "Una corrida". Se manda solo lo que difiere de `config.yaml`.
- Debajo calcula cuántas corridas son y cuánto tardarían con el s/paso de la corrida base, sin
  contar las evaluaciones. Si pedís más de una a la vez, avisa cuánta VRAM usa cada una.
- No se lanza nada si ya hay un entrenamiento en la GPU: pregunta antes y solo sigue si confirmás.

En la vista de la grilla:

- **Cancelar grilla** le manda SIGTERM al lanzador: no arranca ninguna más, y las que están corriendo
  cortan antes del próximo ejercicio y guardan lo hecho.
- **Retomar** corre `step_05_grid.py --resume`: deja las terminadas y vuelve a correr las demás.

### Ver el avance

Cada corrida escribe `progress.json` y muestra una barra en su consola (y en `logs/<corrida>.log`)
después de cada paso y de cada caso de evaluación. La estimación de cuánto falta usa los segundos
por paso y por evaluación medidos en esa misma corrida, así que es mejor después del primer paso
y de la primera evaluación. Para ver todas juntas:

```bash
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_06_progress.py grid-AAAAMMDD-HHMMSS
```

El lanzador de la grilla también imprime ese resumen cada minuto.

### ¿Cuántas a la vez?

Cada corrida es un proceso con su propio Qwen en 4-bit. Correr varias en la misma GPU sirve porque
una sola casi nunca la usa entera: generar token por token con un solo ejercicio deja la GPU
esperando memoria, y entre pasos hay ratos de CPU (sandbox, BM25, registros). Con varias, esos
huecos los llena otra. No es gratis: cuando dos calculan a la vez se reparten la GPU, así que cada
una va más lenta que sola. La ganancia real es el tiempo total de la grilla.

Para elegir `--parallel`: corré `step_02_smoke.py` en la GPU y mirá el `VRAM=` que imprime cada paso
(el pico). Sumale ~1 GB por proceso (contexto de CUDA) y dividí la VRAM de la GPU por eso, dejando
un margen del 10 %. Por ejemplo, con un pico de 12 GB en una GPU de 48 GB entran 3. Si un proceso
se queda sin memoria, falla solo esa corrida y se relanza con `--resume`.

## Topes de generación: los mismos que el agente

- `max_new_tokens` y `max_model_len` salen de `Settings` (`PACERON_MAX_OUTPUT_TOKENS`, hoy 1024,
  y `PACERON_MAX_MODEL_LEN`, hoy 16384), igual que el RagAgent.
- Se corta por el mismo motivo que en producción: un EOS del `generation_config` del modelo
  (`<|im_end|>`, `<|endoftext|>`) o el tope de tokens. No hay otras secuencias de corte.
- Un prefijo que pasa el presupuesto del agente (`max_model_len − max_new_tokens`) se saltea y se
  cuenta; nunca se trunca. Truncar fue lo que rompió el teacher en el exp-01.
- Si una generación llega al tope sin EOS, igual se gradúa, porque es on-policy, y queda marcada
  con `truncated: true`. En el agente sería un error de formato.

## Evaluación

**Sandbox (lo principal).** El student corre dentro del `RagAgent` real: mismo system prompt,
`search_docs` con el índice BGE-M3 + BM25 y el filtro de roles, `respond` y `refuse`, hasta 3
búsquedas. Genera en modo greedy, como el agente. Los casos son todo lo que no se entrena: las
trazas apartadas, las preguntas que DeepSeek no resolvió bien y los escenarios excluidos a mano
(el smartwatch). Se mide:

- **sección en ≤3 búsquedas:** alguna búsqueda trae la sección esperada en su top 3. También se
  registra si la trae la primera búsqueda. Si la misma información está en más de una sección,
  `sandbox_extra_sections` en `config.yaml` las acepta a todas (hoy: "Permitir invitaciones a
  equipos" está en `cuenta-ajustes` y en `equipos-invitaciones-recibidas`).
- **herramienta correcta en cada iteración:** `search_docs` mientras busca; `respond` al final de
  una pregunta; `refuse` en los refusals. En "no documentadas" tiene que buscar antes de responder.
- **close_chat:** `false` en el primer refusal (soft) y `true` en la repregunta (hard).
- **sintaxis:** cada salida cruda del modelo parsea, incluso las que el agente después reintenta.
  Como el agente genera en greedy, el reintento suele salir idéntico: una salida mala tira el caso.
- **sintaxis sin el `</tool_call>` final:** la misma, pero perdonando el cierre que falta. Es el
  error más común del student (en corrida_7, 191 de 217 salidas rotas): escribe el JSON y corta
  con `<|im_end|>`. Solo informa; el éxito se sigue calculando con la sintaxis estricta.

El largo del thinking no se mide.

**Guardrails.** `sandbox_guardrails: true` genera el sandbox con los guardrails del motor en
producción (`paceron_common.guardrails`): nunca « Ronaldo», no terminar con `<thinking>` o
`<tool_call>` abiertos y no abrir `<tool_call>` antes de cerrar `</thinking>`. Viene apagado, así
el sandbox mide el modelo crudo y se puede comparar con las corridas anteriores. En el playground
del monitor hay una casilla con los mismos guardrails. « Ronaldo» importa: en corrida_8, desde el paso
24 explica casi todas las salidas rotas, y aparece cada vez más a medida que entrena (el teacher EMA no
lo castiga lo suficiente). Para medir un checkpoint servido por vLLM o llama.cpp, con o sin
guardrails, está `step_08_sandbox_motor.py` (ver `runbook/inferencia.md`).

**Gradings de evaluación.** El teacher, con la demo, puntúa la salida greedy del student en los
ejercicios apartados. Se registran igual que los de entrenamiento, más el **drift**:
KL(base ‖ student) sobre esa misma salida.

## Qué queda en cada corrida

Todo queda en `var/trainings/exp_01_rag_sdft/runs/<run_name>/`:

| Archivo | Contenido |
|---|---|
| `config.json` | La config completa de la corrida, con los topes ya resueltos. |
| `steps.jsonl` | Una línea por paso: pérdida, KL media, KL por segmento, tokens por segmento, lr, norma del gradiente, norma de las B por tipo de módulo (q/k/v/o/gate/up/down), salteados, segundos y VRAM. |
| `gradings_train.jsonl.gz` | **Cada grading del teacher sobre cada generación del student**, con el detalle por posición que se describe abajo. |
| `gradings_eval.jsonl.gz` | Lo mismo sobre los ejercicios apartados, en cada evaluación, más `drift_kl` y `checks` (sintaxis, herramienta y close_chat frente a la demo). |
| `evals.jsonl` | El resumen de cada evaluación: ejercicios y sandbox. |
| `sandbox_step_XXXX.jsonl` | El detalle del sandbox en el paso XXXX: llamadas, consultas, secciones devueltas, salidas crudas y la respuesta. |
| `report.html` | Se abre con doble clic y se regenera cada `report_every` pasos mientras entrena. |
| `adapter/` | El adapter del student (formato peft) con `sdft_config.json`. |

**Detalle por posición** (un objeto por token generado):

```json
{"tok": " cuota", "id": 76543, "seg": "argument", "w": 1.0,
 "kl": 0.41, "rkl": 0.38, "loss": 0.395, "lp_s": -1.92, "lp_t": -0.31, "h_s": 2.1, "h_t": 0.9,
 "top_s": [[" pago", 0.31], [" cuota", 0.15], ...],
 "top_t": [[" cuota", 0.73], [" pago", 0.08], ...]}
```

| Campo | Qué es |
|---|---|
| `kl` | KL forward, KL(teacher ‖ student), en esa posición. |
| `rkl` | KL reverse, KL(student ‖ teacher), en esa posición. |
| `loss` | La pérdida en esa posición según `loss` (con `mixed` 0,5: la media de `kl` y `rkl`). |
| `lp_s`, `lp_t` | Log-prob del token generado bajo el student y bajo el teacher. |
| `h_s`, `h_t` | Entropías del student y del teacher. |
| `top_s`, `top_t` | Los 10 tokens más probables de cada uno (`log_top_k`). |
| `seg` | A qué parte del mensaje pertenece el token: `thinking`, `tool_name`, `argument` (valores de query, text, message y close_chat), `tool_call_syntax` u `other`. |
| `w` | El peso con que entró en la pérdida. |

Los `.gz` se leen con `rag_sdft_01.grading_log.read_gz(ruta)`, que devuelve un registro por línea.
Si la corrida se corta, lo escrito hasta ese momento se puede leer igual.

## El reporte

- **Curvas:**
  - KL(teacher ‖ student) por paso, de entrenamiento y de evaluación;
  - cuánto aporta cada término a la pérdida (forward y reverse), en entrenamiento y evaluación;
  - KL forward o reverse por segmento del mensaje (se elige arriba del gráfico);
  - drift;
  - las métricas del sandbox en cada evaluación.

  Cada curva tiene su tabla.
- **Explorador token por token:** se elige un grading (de entrenamiento o de evaluación, por paso y
  ejercicio). El texto del student aparece coloreado por la pérdida, la KL forward o la KL reverse de
  cada posición (se elige). Al hacer clic en un
  token se ven, lado a lado, el top-10 del student y el del teacher, con sus probabilidades y el
  token generado marcado. Con ← y → se recorre el texto.

  Se puede filtrar por segmento, y debajo están el texto completo del student y la demostración.

## Máscara por segmento

`segment_weights` pesa la pérdida según el segmento de cada token: 0 lo saca y 2 lo duplica. Por
ejemplo, entrenar solo la llamada a la herramienta y no el razonamiento:

```powershell
python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_03_train.py --set run_name=sin-thinking --set segment_weights.thinking=0
```

Como `kl_by_segment` y `rkl_by_segment` se registran siempre con todos los tokens, también se ve qué hace la KL en las
partes que no se entrenan. `num_loss_tokens_to_skip` saca los primeros N tokens, como en el exp-01.

## Diferencias con el exp-01

- **Demostración:** el teacher ve la demostración de **ese mismo ejercicio**, no 3 demos de otros
  perfiles elegidas por similitud. Va como un mensaje `user` extra al final
  (`demo_placement: extra_user`), con el texto del paper adaptado. `demo_placement: system` la
  pone al final del system prompt.
- **Ejercicios multiturno con herramientas:** el render es el chat template de Qwen, que dibuja el
  rol `tool` igual que en inferencia.
- **Recorrido de los datos:** el set de entrenamiento se recorre en permutaciones (todos los
  ejercicios pasan antes de repetir), en vez de elegir al azar en cada paso.
- **Drift:** se mide contra el modelo base (`disable_adapter()`), que es exactamente el punto de
  partida porque B arranca en cero. Así no hace falta un tercer adapter `init`.
- **peft `set_adapter`:** en peft 0.22 vuelve entrenable al adapter activo entero, A incluida. Todo
  cambio de adapter pasa por `Adapters.use()`, que repone la política de LoRA-FA. En el exp-01 las
  A no llegaban a actualizarse (no estaban en el optimizador), pero sus gradientes sí entraban en
  `clip_grad_norm_`.
- **Pérdida:** el exp-01 usaba solo la KL forward; acá la de por defecto es la simétrica
  (`loss: mixed`, `loss_mix: 0.5`). Con `--set loss=forward` se vuelve a la del exp-01.
- **Scripts por pasos** en vez de notebooks, con tests unitarios en `tests/`:

```powershell
python -m uv run pytest packages/training/experiments -q
```

## Propuestas de interpretabilidad (no implementadas)

Los registros ya alcanzan para algunas de estas. Las que tocan el modelo quedan para decidir.

1. **Tokens de desacuerdo.** Las posiciones donde el top-1 del teacher no coincide con el del
   student, seguidas para un mismo ejercicio a lo largo de los pasos: ¿se cierran primero los
   argumentos o la sintaxis? Sale de `gradings_*.jsonl.gz`, sin GPU.
2. **KL forward contra reverse por segmento.** Si `rkl` es mucho mayor que `kl` en `argument`, el
   student concentra masa donde el teacher no la pone (modo-seeking). Puede guiar la máscara.
   También sale de los registros.
3. **Atención del teacher a la demo.** Qué fracción de la atención del teacher, en cada posición, va
   a los tokens de la demostración, a los documentos del `tool` o al pedido del usuario. Muestra si
   copia la demo o razona con los documentos. Necesita `output_attentions` en el forward del teacher
   (más memoria).
4. **Logit lens student/teacher.** Proyectar el residual de cada capa al vocabulario para ver en qué
   capa aparece la diferencia que mete la demo.
5. **Dónde aprende el adapter.** La norma de las B por capa y por módulo a lo largo de los pasos (ya
   se registra por tipo de módulo en `steps.jsonl`; faltaría por capa) y su SVD en los checkpoints
   (`save_every`).
6. **Máscara aprendida desde los datos.** Pesar cada token por `max(0, lp_t − lp_s)` (cuánto más
   seguro está el teacher) en vez de por segmento fijo.
