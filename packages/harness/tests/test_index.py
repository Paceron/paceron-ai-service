from pathlib import Path

import pytest

from paceron_harness.rag.corpus import load_corpus
from paceron_harness.rag.index import NO_RESULTS, Index, format_results
from paceron_harness.testing import FakeEmbedder

FIXTURE = Path(__file__).parent / "fixtures" / "corpus_mini"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(FIXTURE)


@pytest.fixture
def index(corpus):
    return Index.build(corpus, FakeEmbedder(), cache_dir=None)


def test_filters_by_role(index):
    for q in ["conectar mercado pago para cobrar", "aceptar corredores", "pagar cuota"]:
        assert all(s.role != "trainer" for s in index.search(q, ["runner"]))
    ids = [s.id for s in index.search("conectar mercado pago", ["trainer"])]
    assert ids[0] == "pagos-conectar"


def test_role_both_always_visible(index):
    for roles in (["runner"], ["trainer"]):
        assert "equipos-varios" in [s.id for s in index.search("varios equipos al mismo tiempo", roles)]


def test_runner_and_trainer_sees_everything(index):
    ids = [s.id for s in index.search("equipo", ["runner", "trainer"], k=10)]
    assert len(ids) == 5


def test_top3_and_stable_order(index):
    a = [s.id for s in index.search("cuota del equipo", ["runner", "trainer"])]
    b = [s.id for s in index.search("cuota del equipo", ["runner", "trainer"])]
    assert len(a) == 3 and a == b


def test_relevant_section_first(index):
    assert index.search("pagar la cuota con mercado pago", ["runner"])[0].id == "pagos-cuota"


def test_empty_query_returns_empty(index):
    assert index.search("", ["runner"]) == []
    assert index.search("¿de la que?", ["runner"]) == []


def test_formats_area_once_per_area(index, corpus):
    secs = [s for s in corpus.sections if s.area == "pagos"]
    text = format_results(secs, corpus)
    assert text.count('<area id="pagos"') == 1
    assert text.count("<doc ") == 2
    assert text.index("<area") < text.index("<doc")
    assert '<doc id="pagos-cuota" title="Pagar la cuota del equipo">' in text


def test_format_no_results(corpus):
    assert format_results([], corpus) == NO_RESULTS


def test_cache_reuses(corpus, tmp_path):
    e1 = FakeEmbedder()
    Index.build(corpus, e1, cache_dir=tmp_path)
    assert e1.calls == 1
    assert list(tmp_path.glob(f"index-{corpus.hash[:16]}-fake.npy"))
    e2 = FakeEmbedder()
    idx = Index.build(corpus, e2, cache_dir=tmp_path)
    assert e2.calls == 0
    assert idx.search("cuota", ["runner"])


@pytest.mark.slow
def test_bge_m3_real(corpus):
    from paceron_harness.rag.embedder import BGEM3Embedder

    idx = Index.build(corpus, BGEM3Embedder(), cache_dir=None)
    assert idx.search("¿cómo abono la mensualidad?", ["runner"])[0].id == "pagos-cuota"


def test_search_scored_matches_search(index):
    for q, roles in [("pagar cuota", ["runner"]), ("aceptar corredores", ["trainer"]), ("equipos", ["runner", "trainer"])]:
        hits = index.search_scored(q, roles, k=3)
        assert [h.section.id for h in hits] == [s.id for s in index.search(q, roles, k=3)]
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= h.score <= 1.0 for h in hits)
        assert all(isinstance(h.semantic, float) and isinstance(h.lexical, float) for h in hits)


def test_search_scored_empty_query(index):
    assert index.search_scored("de la", ["runner"]) == []
