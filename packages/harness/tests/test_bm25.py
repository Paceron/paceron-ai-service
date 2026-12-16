from paceron_harness.rag.bm25 import BM25, tokenize_es


def test_tokenize_strips_accents_and_stopwords():
    assert tokenize_es("¿Cómo PAGO la cuota del equipo?") == ["pago", "cuota", "equipo"]


def test_tokenize_empty():
    assert tokenize_es("") == []
    assert tokenize_es("¿de la que?") == []


def test_bm25_prefers_rare_term():
    docs = [
        tokenize_es("equipo cuota equipo"),
        tokenize_es("equipo calendario"),
        tokenize_es("equipo mercado pago"),
    ]
    scores = BM25(docs).scores(tokenize_es("equipo mercado"))
    assert scores.argmax() == 2


def test_bm25_zero_for_unknown_terms():
    scores = BM25([tokenize_es("cuota"), tokenize_es("equipo")]).scores(["inexistente"])
    assert scores.tolist() == [0.0, 0.0]
