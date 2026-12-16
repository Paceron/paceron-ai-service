from paceron_harness.context import User
from paceron_harness.store import SessionStore


def test_store_round_trip(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    sid = store.create_session("rag", User("Ana", ("runner", "trainer")))
    row = store.session(sid)
    assert row.harness == "rag" and row.status == "open"
    assert row.user == User("Ana", ("runner", "trainer"))

    msgs = [
        {"role": "user", "content": "<context>…</context>\n<query>\nhola\n</query>"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "t1"},
        {"role": "assistant", "content": "a2"},
    ]
    store.append(sid, msgs, ["hola", None, None, "¡Hola!"])
    assert store.history(sid) == msgs
    vis = store.visible(sid)
    assert [(v["role"], v["text"]) for v in vis] == [("user", "hola"), ("assistant", "¡Hola!")]
    assert all(v["created_at"] for v in vis)

    store.append(sid, [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "a3"}], ["chau", "Chau."])
    assert [m["content"] for m in store.history(sid)][-2:] == ["u2", "a3"]


def test_store_close(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    sid = store.create_session("rag", User("Ana", ("runner",)))
    store.close(sid)
    assert store.session(sid).status == "closed"
    assert store.session("nope") is None


def test_store_persists_across_instances(tmp_path):
    sid = SessionStore(tmp_path / "s.db").create_session("rag", User("Ana", ("runner",)))
    assert SessionStore(tmp_path / "s.db").session(sid) is not None
