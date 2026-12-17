# 0001. El SQL lo ejecuta Go, no el servidor de IA

- **Estado:** aceptada (2026-12-16)
- **Afecta a:** harness SQL (plan 2) y backend de Paceron en Go

## Contexto

El harness de consultas sobre equipos genera SQL a partir de una pregunta en lenguaje natural de un entrenador ("¿quién corrió más kilómetros este mes?"). Ese SQL tiene que correr contra la base de Paceron. El servidor de IA es público (repo open source) y corre en RunPod o en una máquina local; la base de producción tiene datos personales y de pagos.

## Decisión

El servidor de IA **nunca** se conecta a la base. Genera el SQL y se lo pasa a Go, que lo ejecuta y le devuelve las filas.

1. Go manda el mensaje del entrenador: `POST /v1/sql/sessions/{id}/messages`.
2. Si el modelo quiere consultar la base, la respuesta trae `status: "awaiting_execution"` y el SQL propuesto.
3. Go ejecuta el SQL y devuelve el resultado: `PUT /v1/sql/sessions/{id}/execution` con `{"rows": [...], "total": N, "error": null}`.
   - Como mucho 10 filas en `rows`; `total` dice cuántas había.
   - Si falla, `rows` vacío y `error` con el mensaje de la base (sin datos sensibles).
4. El agente sigue con esas filas y termina con `answered`, `refused`, `closed` o una nueva `awaiting_execution` (hasta 3 por mensaje).

Go es responsable de la seguridad de la consulta, no el modelo:

- Ejecuta en una transacción de **solo lectura**, con un usuario de base sin permisos de escritura y con timeout.
- Restringe a los **corredores de los equipos del entrenador** que pregunta (vista o filtro por `trainer_id`); el modelo no puede ampliar ese alcance.
- Rechaza tablas y columnas prohibidas: contraseñas, DNI, tokens, pagos y mensajes de sesiones en vivo. De `users`, solo `id`, `name`, `surname` y `status`.

## Consecuencias

- El servidor de IA no tiene credenciales de base: si alguien lo compromete, no llega a los datos.
- El contrato del harness SQL tiene un estado intermedio (`awaiting_execution`) que el RAG no tiene; Go tiene que implementar el `PUT`.
- El modelo ve como mucho 10 filas por consulta: preguntas que necesitan más datos se resuelven con agregaciones (`SUM`, `AVG`, `COUNT`) en el propio SQL.
- Para entrenar y probar, el harness usa una base SQLite con datos inventados que simula a Go (plan 2).
