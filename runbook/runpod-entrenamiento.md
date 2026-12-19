# Entrenar en RunPod

Cómo preparar un pod para los experimentos de `packages/training/experiments/` y mirarlos desde la
PC con el monitor (`apps/training-monitor/`).

## Todo va en `/workspace`

En un pod de RunPod hay dos discos:

| Disco | Dónde | ¿Sobrevive? |
|---|---|---|
| Disco del contenedor | todo lo que no es `/workspace` (`/root`, `/tmp`, …) | **No**: se borra cuando el pod se reinicia o se edita (por ejemplo, al agregar un puerto) |
| Volumen | `/workspace` | Sí, mientras exista el pod (o el network volume) |

Por eso el repo, el entorno de Python, el modelo bajado de Hugging Face, el índice del RAG y las
corridas van todos en `/workspace`. Así, un reinicio no obliga a bajar 15 GB de nuevo ni pierde
corridas.

```bash
cat >> ~/.bashrc <<'EOF'
export HF_HOME=/workspace/hf                  # modelos de Hugging Face (~15 GB para Qwen2.5-7B)
export UV_CACHE_DIR=/workspace/.uv-cache       # paquetes que baja uv
export UV_LINK_MODE=copy                       # el caché y el .venv pueden quedar en discos distintos
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
source ~/.bashrc
```

`~/.bashrc` vive en el disco del contenedor: si el pod se reinicia, hay que volver a correr ese
bloque (el resto queda).

## Preparar el pod (una vez)

```bash
cd /workspace
git clone https://github.com/Paceron/paceron-ai-service && cd paceron-ai-service
pip install uv
uv sync --all-packages --extra gpu
```

**Los datos no están en git.** Copiarlos desde la PC con `scp` (no copiar `.env`: el pod no lo
necesita):

```
var/dataset/rag_ejercicios.jsonl
var/preguntas/preguntas.jsonl
var/escenarios/refusals.json
var/escenarios/no_documentadas.json
```

Después, los pasos del experimento (ver su README):

```bash
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_01_prepare_data.py
uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_02_smoke.py
```

El índice del RAG se cachea en `~/.cache/paceron-ai` por defecto; para que sobreviva, pasá
`--set index_cache=/workspace/.cache/paceron-ai` o cambialo en `config.yaml`.

## Lanzar en segundo plano

Con `setsid nohup … < /dev/null &` el proceso sigue aunque se cierre la terminal o el SSH:

```bash
setsid nohup uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_03_train.py \
  --set run_name=mi-corrida > /workspace/train.log 2>&1 < /dev/null &
```

Las corridas quedan en `/workspace/paceron-ai-service/var/trainings/<experimento>/runs/`. Más fácil:
lanzarlas desde el monitor.

## Monitor: API en el pod, página en la PC

La API corre en el pod y escucha **solo en `127.0.0.1`**: no queda nada público. Desde la PC se
llega por un túnel SSH.

**1. En el pod**, levantar la API:

```bash
cd /workspace/paceron-ai-service
setsid nohup uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_07_monitor.py \
  > /workspace/monitor.log 2>&1 < /dev/null &
sleep 5; grep "Token" /workspace/monitor.log
```

Al arrancar imprime un token nuevo (cambia cada vez que se reinicia la API). Si querés uno fijo,
exportá `PACERON_MONITOR_TOKEN` antes de lanzarla; no lo guardes en el repo.

**2. En la PC**, abrir el túnel y dejar la terminal abierta (los datos de conexión salen de la
pestaña *Connect* del pod):

```powershell
ssh -N -L 8200:127.0.0.1:8200 root@<IP> -p <PUERTO> -i <tu clave>
```

**3.** Abrir `apps/training-monitor/index.html` en el navegador y pegar:
- URL de la API: `http://127.0.0.1:8200`
- el token del paso 1

El token se guarda solo en la pestaña (sessionStorage): al cerrarla, se borra. No queda en ningún
archivo.

## Al terminar

- Bajar las corridas que te interesen (desde el monitor, o `scp -r` de la carpeta `runs/<corrida>`).
- Si agregaste una clave SSH temporal al pod, sacala de `~/.ssh/authorized_keys`.
- Apagar el pod. Si no lo vas a usar más, borrarlo: el volumen `/workspace` se cobra mientras exista.
