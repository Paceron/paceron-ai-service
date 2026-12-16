"""Corpus del RAG: markdown con secciones separadas por tags XML.

Tres niveles:
- `<paceron>`: qué es Paceron (va en el system prompt).
- `<area id title>`: resumen de un área funcional; acompaña a cada sección que se devuelve.
- `<section id area title role source>`: la unidad que se busca y se devuelve.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from paceron_common.tokens import count_tokens

ROLES = {"runner", "trainer", "both"}
PACERON_MAX = 300
AREA_MIN, AREA_MAX = 150, 250
SECTION_MAX = 1000
FORBIDDEN_TAGS = ("<tool_call>", "<thinking>", "<context>", "<query>", "<tool_response>")

_REQUIRED = {"paceron": (), "area": ("id", "title"), "section": ("id", "area", "title", "role", "source")}
_BLOCK = re.compile(r"<(paceron|area|section)\b([^>]*)>(.*?)</\1>", re.DOTALL)
_ATTR = re.compile(r'(\w+)="([^"]*)"')
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


class CorpusError(Exception):
    """El archivo no respeta la estructura (no es un problema de contenido)."""


@dataclass(frozen=True)
class Area:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Section:
    id: str
    area: str
    title: str
    role: str
    source: str
    text: str


@dataclass(frozen=True)
class Corpus:
    paceron: str
    areas: dict[str, Area]
    sections: list[Section]
    hash: str


def load_corpus(directory: Path) -> Corpus:
    paceron: str | None = None
    areas: dict[str, Area] = {}
    sections: list[Section] = []
    digest = hashlib.sha256()

    for path in sorted(Path(directory).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        digest.update(path.name.encode() + b"\0" + raw.encode("utf-8") + b"\0")

        leftover = _COMMENT.sub("", _BLOCK.sub("", raw)).strip()
        if leftover:
            raise CorpusError(f"{path.name}: texto fuera de los tags o tag sin cerrar: {leftover[:60]!r}")

        for tag, attr_text, body in _BLOCK.findall(raw):
            attrs = dict(_ATTR.findall(attr_text))
            missing = [a for a in _REQUIRED[tag] if a not in attrs]
            if missing:
                raise CorpusError(f"{path.name}: <{tag}> sin atributo(s) {', '.join(missing)}")
            text = body.strip()
            if tag == "paceron":
                if paceron is not None:
                    raise CorpusError(f"{path.name}: hay más de un <paceron>")
                paceron = text
            elif tag == "area":
                if attrs["id"] in areas:
                    raise CorpusError(f"{path.name}: el área {attrs['id']} está repetida")
                areas[attrs["id"]] = Area(attrs["id"], attrs["title"], text)
            else:
                sections.append(
                    Section(attrs["id"], attrs["area"], attrs["title"], attrs["role"], attrs["source"], text)
                )

    return Corpus(paceron or "", areas, sections, digest.hexdigest())


def validate_corpus(c: Corpus, count: Callable[[str], int] = count_tokens) -> list[str]:
    problems: list[str] = []

    if not c.paceron:
        problems.append("Falta el bloque <paceron>.")
    elif (n := count(c.paceron)) > PACERON_MAX:
        problems.append(f"<paceron> tiene {n} tokens (máximo {PACERON_MAX}).")

    ids = list(c.areas) + [s.id for s in c.sections]
    for id_, times in Counter(ids).items():
        if times > 1:
            problems.append(f"id duplicado: {id_} ({times} veces).")

    for a in c.areas.values():
        n = count(a.text)
        if not AREA_MIN <= n <= AREA_MAX:
            problems.append(f"Área {a.id}: {n} tokens (tiene que estar entre {AREA_MIN} y {AREA_MAX}).")

    for s in c.sections:
        if s.area not in c.areas:
            problems.append(f"Sección {s.id}: el área {s.area} no existe.")
        if s.role not in ROLES:
            problems.append(f"Sección {s.id}: role {s.role} inválido (runner, trainer o both).")
        if not s.text:
            problems.append(f"Sección {s.id}: está vacía.")
        elif (n := count(s.text)) > SECTION_MAX:
            problems.append(f"Sección {s.id}: {n} tokens (máximo {SECTION_MAX}).")

    texts = [("<paceron>", c.paceron)] + [(f"Área {a.id}", a.text) for a in c.areas.values()]
    texts += [(f"Sección {s.id}", s.text) for s in c.sections]
    for where, text in texts:
        for tag in FORBIDDEN_TAGS:
            if tag in text:
                problems.append(f"{where}: contiene el tag reservado {tag}.")

    return problems


def coverage(c: Corpus, app_routes: list[str]) -> list[str]:
    """Rutas de la app que ninguna sección menciona en su `source`."""
    sources = {p.strip() for s in c.sections for p in s.source.split(",")}
    return sorted(r for r in app_routes if r not in sources)
