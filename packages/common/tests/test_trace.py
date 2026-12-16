from paceron_common.trace import Trace


def test_trace_json_round_trip():
    t = Trace(
        id="RAG-pagos-1#0",
        scenario="RAG-pagos-1",
        harness="rag",
        model="deepseek/deepseek-chat-v3.1",
        provider="openrouter",
        prompt_version="rag@1",
        corpus_hash="abc123",
        messages=[{"role": "user", "content": "¿Cómo pago la cuota del equipo?"}],
        tokens={"prompt": 1200, "completion": 80},
        cost_usd=0.0004,
        checks={"format": True, "mentions": False},
        created_at="2026-12-16T10:00:00-03:00",
    )
    s = t.to_json()
    assert "\n" not in s
    assert "¿Cómo pago" in s
    assert Trace.from_json(s) == t
