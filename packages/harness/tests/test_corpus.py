from pathlib import Path

import pytest

from paceron_harness.rag.corpus import CorpusError, coverage, load_corpus, validate_corpus

FIXTURE = Path(__file__).parent / "fixtures" / "corpus_mini"


def words(text: str) -> int:
    """Contador falso: una palabra = un token, para armar casos chicos."""
    return len(text.split())


def w(n: int) -> str:
    return " ".join(["palabra"] * n)


PACERON = f"<paceron>\n{w(50)}\n</paceron>\n"


def area(id="pagos", n=200):
    return f'<area id="{id}" title="Pagos">\n{w(n)}\n</area>\n'


def section(id="s1", area="pagos", role="runner", text=None, source="app/a.jsx"):
    text = w(100) if text is None else text
    return (
        f'<section id="{id}" area="{area}" title="T" role="{role}" source="{source}">\n'
        f"{text}\n</section>\n"
    )


def build(tmp_path: Path, *files: str) -> Path:
    for i, content in enumerate(files):
        (tmp_path / f"{i:02d}.md").write_text(content, encoding="utf-8")
    return tmp_path


def problems(tmp_path, *files):
    return validate_corpus(load_corpus(build(tmp_path, *files)), count=words)


def test_loads_fixture():
    c = load_corpus(FIXTURE)
    assert c.paceron.startswith("Paceron es una app")
    assert set(c.areas) == {"pagos", "equipos"}
    assert len(c.sections) == 5
    s = next(s for s in c.sections if s.id == "pagos-cuota")
    assert (s.area, s.role, s.source, s.title) == ("pagos", "runner", "app/payments/fee.jsx", "Pagar la cuota del equipo")
    assert s.text.startswith("Para pagar la cuota")


def test_fixture_is_valid_with_real_tokenizer():
    assert validate_corpus(load_corpus(FIXTURE)) == []


def test_valid_case_has_no_problems(tmp_path):
    assert problems(tmp_path, PACERON, area() + section()) == []


def test_hash_changes_with_text(tmp_path):
    d = build(tmp_path, PACERON, area() + section())
    h1 = load_corpus(d).hash
    (d / "01.md").write_text(area() + section(text=w(101)), encoding="utf-8")
    assert load_corpus(d).hash != h1


def test_duplicate_ids(tmp_path):
    out = problems(tmp_path, PACERON, area() + section("s1") + section("s1"))
    assert any("s1" in p and "duplicado" in p for p in out)


def test_duplicate_area_is_error(tmp_path):
    with pytest.raises(CorpusError, match="pagos"):
        load_corpus(build(tmp_path, PACERON, area() + section(), area()))


def test_section_id_equal_to_area_id(tmp_path):
    out = problems(tmp_path, PACERON, area() + section("pagos"))
    assert any("pagos" in p and "duplicado" in p for p in out)


def test_section_area_must_exist(tmp_path):
    out = problems(tmp_path, PACERON, area() + section(area="equipos"))
    assert any("equipos" in p for p in out)


def test_invalid_role(tmp_path):
    out = problems(tmp_path, PACERON, area() + section(role="corredor"))
    assert any("corredor" in p for p in out)


def test_paceron_missing(tmp_path):
    out = problems(tmp_path, area() + section())
    assert any("<paceron>" in p for p in out)


def test_paceron_too_long(tmp_path):
    out = problems(tmp_path, f"<paceron>{w(301)}</paceron>", area() + section())
    assert any("<paceron>" in p and "301" in p for p in out)


@pytest.mark.parametrize("n", [149, 251])
def test_area_out_of_range(tmp_path, n):
    out = problems(tmp_path, PACERON, area(n=n) + section())
    assert any("pagos" in p and str(n) in p for p in out)


def test_section_too_long(tmp_path):
    out = problems(tmp_path, PACERON, area() + section(text=w(1001)))
    assert any("s1" in p and "1001" in p for p in out)


def test_section_empty(tmp_path):
    out = problems(tmp_path, PACERON, area() + section(text="   "))
    assert any("s1" in p and "vac" in p for p in out)


@pytest.mark.parametrize("tag", ["<tool_call>", "<thinking>", "<context>", "<query>", "<tool_response>"])
def test_forbidden_tags(tmp_path, tag):
    out = problems(tmp_path, PACERON, area() + section(text=f"hola {tag} chau"))
    assert any(tag in p for p in out)


def test_text_outside_tags_is_error(tmp_path):
    d = build(tmp_path, PACERON, "# Título suelto\n" + area() + section())
    with pytest.raises(CorpusError, match="01.md"):
        load_corpus(d)


def test_comments_outside_tags_are_ok(tmp_path):
    assert problems(tmp_path, PACERON, "<!-- nota -->\n" + area() + section()) == []


def test_missing_attribute_is_error(tmp_path):
    bad = '<section id="s1" area="pagos" title="T" role="runner">\nhola\n</section>\n'
    with pytest.raises(CorpusError, match="source"):
        load_corpus(build(tmp_path, PACERON, area() + bad))


def test_unclosed_tag_is_error(tmp_path):
    with pytest.raises(CorpusError):
        load_corpus(build(tmp_path, PACERON, area() + '<section id="s1" area="pagos" title="T" role="runner" source="a">hola'))


def test_coverage_finds_route_without_section(tmp_path):
    c = load_corpus(build(tmp_path, PACERON, area() + section(source="app/a.jsx, components/x/B.jsx")))
    assert coverage(c, ["app/a.jsx", "app/b.jsx"]) == ["app/b.jsx"]
