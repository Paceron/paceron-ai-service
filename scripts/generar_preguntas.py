"""Genera una pregunta por sección del corpus con DeepSeek (OpenRouter), eligiendo uno de 4 perfiles.

Uso: python -m uv run python scripts/generar_preguntas.py [--solo N] [--salida var/preguntas/preguntas.jsonl]
La clave sale de OPENROUTER_API_KEY (entorno o .env); nunca se imprime.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from paceron_engine.clients import openrouter_client
from paceron_harness.rag.corpus import load_corpus

ROOT = Path(__file__).resolve().parents[1]

PERFILES = [
    {"id": 1, "user": "Juan Perez", "roles": ["runner"], "date": "2026-12-18 15:03 (America/Argentina/Cordoba)"},
    {"id": 2, "user": "Agustina González", "roles": ["runner"], "date": "2027-02-07 07:03 (America/Argentina/Mendoza)"},
    {"id": 3, "user": "Mariana Zárate", "roles": ["runner", "trainer"], "date": "2027-01-15 10:03 (America/Argentina/Buenos_Aires)"},
    {"id": 4, "user": "Carlos Moreno", "roles": ["runner", "trainer"], "date": "2027-01-15 10:03 (America/Argentina/Rio_Gallegos)"},
]

PROMPT = """Sos un generador de datos para validar una arquitectura RAG para una aplicación de running, donde hay entrenadores que gestionan (y le cobran) a equipos (con grupos internos) de corredores. Tambien tiene gamificación, métricas de corredores, etc. Vas a tener que generar preguntas por cada una de las secciones. Se te va a proveer una sección en conjunto con la descripción del área del corpus en la que está.

<area id="{area_id}" title="{area_title}">
{area_text}
</area>
<section id="{sec_id}" title="{sec_title}" role="{sec_role}">
{sec_text}
</section>

Selecciona un usuario (intenta mantenerlos de forma equilibrada, pero hay cosas que solo le interesan a los corredores o a los entrenadores. los perfiles que tienen ambos es porque en realidad son solo entrenadores o principalmente, ya que no se puede ser entrenador sin tener tambien el perfil corredor, pero bueno vos NO podés ser tu propio entrenador por ejemplo, la app tiene esas cosillas...), escribe una pregunta y guárdala a continuación en formato JSON:

{perfiles}

respuesta: {{"id": x, "pregunta": "x"}}

Respondé solo con ese JSON, sin texto antes ni después."""


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        sys.exit("Falta OPENROUTER_API_KEY (entorno o .env).")
    return key


def _elegibles(section_role: str) -> list[dict]:
    # Una sección de entrenador no tiene sentido para un perfil que solo es corredor.
    if section_role == "trainer":
        return [p for p in PERFILES if "trainer" in p["roles"]]
    return PERFILES


def _perfiles(conteo: dict[int, int], elegibles: list[dict]) -> str:
    # El modelo tiende a elegir el primero: ordenar del menos al más elegido equilibra.
    bloques = []
    for p in sorted(elegibles, key=lambda p: (conteo[p["id"]], p["id"])):
        bloques.append(
            f"id: {p['id']}\nuser: {p['user']}\nroles: {', '.join(p['roles'])}\n"
            f"date: {p['date']}\nveces_elegido_hasta_ahora: {conteo[p['id']]}"
        )
    return "\n\n".join(bloques)


def _parse(texto: str) -> dict:
    m = re.search(r"\{.*\}", texto, re.S)
    if not m:
        raise ValueError(f"sin JSON: {texto[:200]!r}")
    d = json.loads(m.group(0))
    if int(d["id"]) not in {p["id"] for p in PERFILES} or not str(d["pregunta"]).strip():
        raise ValueError(f"JSON inválido: {d}")
    return {"id": int(d["id"]), "pregunta": str(d["pregunta"]).strip()}


FEEDBACK = """

Ya generaste antes una pregunta para esta sección y la revisión humana la rechazó.
Pregunta rechazada ({usuario}): "{pregunta}"
Motivo: {motivo}
Generá una pregunta nueva que corrija ese problema."""


def _generar(client, prompt: str, s, elegibles: list[dict]) -> tuple[dict, dict, float]:
    costo = 0.0
    for intento in range(3):
        c = client.complete([{"role": "user", "content": prompt}], max_tokens=300, temperature=0.9)
        costo += c.cost_usd or 0.0
        try:
            r = _parse(c.text)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            print(f"  reintento {intento + 1} en {s.id}: {e}", file=sys.stderr)
            continue
        perfil = next(p for p in PERFILES if p["id"] == r["id"])
        if perfil not in elegibles:
            print(f"  reintento {intento + 1} en {s.id}: eligió a {perfil['user']}, que no corresponde", file=sys.stderr)
            continue
        return r, perfil, costo
    raise RuntimeError(f"{s.id}: no salió una pregunta válida")


def rehacer(args) -> None:
    corpus = load_corpus(ROOT / "corpus" / "rag")
    secs = {s.id: s for s in corpus.sections}
    client = openrouter_client(_api_key(), "deepseek/deepseek-chat-v3.1")
    salida = ROOT / args.salida
    filas = [json.loads(line) for line in salida.read_text(encoding="utf-8").splitlines() if line.strip()]
    conteo = {p["id"]: sum(f["id"] == p["id"] for f in filas) for p in PERFILES}
    solo_ent = {x.strip() for x in args.solo_entrenadores.split(",") if x.strip()}
    malas = [r for r in json.loads((ROOT / args.rehacer).read_text(encoding="utf-8")) if r.get("veredicto") == "mala"]
    costo = 0.0
    for m in malas:
        s, a = secs[m["section"]], corpus.areas[secs[m["section"]].area]
        vieja = next(f for f in filas if f["section"] == s.id)
        elegibles = _elegibles("trainer" if s.id in solo_ent else s.role)
        prompt = PROMPT.format(
            area_id=a.id, area_title=a.title, area_text=a.text.strip(),
            sec_id=s.id, sec_title=s.title, sec_role=s.role, sec_text=s.text.strip(),
            perfiles=_perfiles(conteo, elegibles),
        ) + FEEDBACK.format(usuario=vieja["user"], pregunta=vieja["pregunta"], motivo=m["motivo"])
        r, perfil, c = _generar(client, prompt, s, elegibles)
        costo += c
        conteo[vieja["id"]] -= 1
        conteo[r["id"]] += 1
        nueva = {"section": s.id, "area": s.area, "section_role": s.role, **perfil, "pregunta": r["pregunta"]}
        filas[filas.index(vieja)] = nueva
        print(f"{s.id}\n  antes ({vieja['user']}): {vieja['pregunta']}\n  ahora ({perfil['user']}): {r['pregunta']}")
    salida.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in filas), encoding="utf-8")
    print(f"\nCosto aproximado: US$ {costo:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", type=int, default=0, help="procesar solo las primeras N secciones")
    ap.add_argument("--salida", default="var/preguntas/preguntas.jsonl")
    ap.add_argument("--rehacer", help="clasificacion.json: regenera solo las malas, pasando la pregunta rechazada y el motivo")
    ap.add_argument("--solo-entrenadores", default="", help="secciones (separadas por coma) que solo puede preguntar un perfil entrenador")
    args = ap.parse_args()
    if args.rehacer:
        rehacer(args)
        return

    corpus = load_corpus(ROOT / "corpus" / "rag")
    client = openrouter_client(_api_key(), "deepseek/deepseek-chat-v3.1")
    salida = ROOT / args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)

    secciones = corpus.sections[: args.solo or None]
    conteo = {p["id"]: 0 for p in PERFILES}
    costo = 0.0
    with salida.open("w", encoding="utf-8") as fh:
        for i, s in enumerate(secciones, 1):
            a = corpus.areas[s.area]
            prompt = PROMPT.format(
                area_id=a.id, area_title=a.title, area_text=a.text.strip(),
                sec_id=s.id, sec_title=s.title, sec_role=s.role, sec_text=s.text.strip(),
                perfiles=_perfiles(conteo, _elegibles(s.role)),
            )
            for intento in range(3):
                c = client.complete([{"role": "user", "content": prompt}], max_tokens=300, temperature=0.9)
                costo += c.cost_usd or 0.0
                try:
                    r = _parse(c.text)
                except (ValueError, KeyError, json.JSONDecodeError) as e:
                    print(f"  reintento {intento + 1} en {s.id}: {e}", file=sys.stderr)
                    continue
                perfil = next(p for p in PERFILES if p["id"] == r["id"])
                # Una sección de entrenador no puede preguntarla un perfil que solo es corredor.
                if perfil not in _elegibles(s.role):
                    print(f"  reintento {intento + 1} en {s.id}: eligió a {perfil['user']} (solo corredor)", file=sys.stderr)
                    continue
                break
            else:
                print(f"[{i}/{len(secciones)}] {s.id}: FALLÓ", file=sys.stderr)
                continue
            conteo[r["id"]] += 1
            fila = {"section": s.id, "area": s.area, "section_role": s.role, **perfil, "pregunta": r["pregunta"]}
            fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i}/{len(secciones)}] {s.id} -> {perfil['user']}: {r['pregunta']}")
    print(f"\nConteo por perfil: { {p['user']: conteo[p['id']] for p in PERFILES} }")
    print(f"Costo aproximado: US$ {costo:.4f} -> {salida.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
