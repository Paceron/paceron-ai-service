import json

from rag_sdft_01 import sandbox


def asst(name, **arguments):
    call = json.dumps({"name": name, "arguments": arguments})
    return {"role": "assistant", "content": f"<thinking>t</thinking>\n<tool_call>\n{call}\n</tool_call>"}


def tool(*ids):
    return {"role": "tool", "content": "\n".join(f'<doc id="{i}" title="x">y</doc>' for i in ids)}


def test_check_turn_answer_after_searches():
    c = sandbox.calls([asst("search_docs", query="a"), tool("x"), asst("search_docs", query="b"), tool("s"),
                       asst("respond", text="r")])
    assert [x["name"] for x in c] == ["search_docs", "search_docs", "respond"] and c[1]["docs"] == ["s"]
    r = sandbox.check_turn("answered", "answered", c)
    assert r == {"tool_ok": True, "iterations": 3, "iterations_ok": 3, "close_chat_ok": None}


def test_check_turn_wrong_tools_and_close_chat():
    c = sandbox.calls([asst("respond", text="x"), asst("refuse", message="no", close_chat=True)])
    r = sandbox.check_turn("refused", "closed", c)
    assert r["tool_ok"] is False and r["iterations_ok"] == 1 and r["close_chat_ok"] is False
    ok = sandbox.check_turn("closed", "closed", sandbox.calls([asst("refuse", message="no", close_chat=True)]))
    assert ok["tool_ok"] and ok["close_chat_ok"]


class FakeResult:
    def __init__(self, status, messages, text=""):
        self.status, self.messages, self.text, self.error = status, messages, text, None


class FakeAgent:
    def __init__(self, client, replies):
        self.client, self.replies = client, list(replies)

    def reply(self, user, history, text, now):
        status, msgs, raws = self.replies.pop(0)
        self.client.raw_outputs.extend(raws)
        return FakeResult(status, [{"role": "user", "content": text}, *msgs])


class FakeClient:
    def __init__(self):
        self.raw_outputs = []


GOOD = asst("search_docs", query="q")["content"]
DATE = "2026-12-18 15:03 (America/Argentina/Cordoba)"


def test_question_hit_within_three_searches():
    client = FakeClient()
    msgs = [asst("search_docs", query="a"), tool("x", "y", "z"), asst("search_docs", query="b"),
            tool("target", "y"), asst("respond", text="ok")]
    agent = FakeAgent(client, [("answered", msgs, [GOOD, GOOD, GOOD])])
    case = {"id": "eval:target", "kind": "question", "user": "J", "roles": ["runner"], "date": DATE,
            "target_section": "target", "turns": [{"text": "q", "expect": "answered"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["retrieval_hit"] and not r["retrieval_hit_first"] and r["tool_ok"] and r["syntax_ok"] and r["success"]


def test_question_accepts_any_of_its_valid_sections():
    # La misma info está en dos secciones: traer cualquiera de las dos cuenta como acierto.
    client = FakeClient()
    msgs = [asst("search_docs", query="a"), tool("otra", "tambien", "z"), asst("respond", text="ok")]
    agent = FakeAgent(client, [("answered", msgs, [GOOD, GOOD])])
    case = {"id": "eval:target", "kind": "question", "user": "J", "roles": ["runner"], "date": DATE,
            "target_section": "target", "target_sections": ["target", "tambien"],
            "turns": [{"text": "q", "expect": "answered"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["retrieval_hit"] and r["retrieval_hit_first"] and r["success"]


def test_missing_close_tag_counts_only_in_lenient_syntax():
    no_close = GOOD.replace("\n</tool_call>", "")
    assert not sandbox.syntax_ok(no_close) and sandbox.only_missing_close(no_close)
    assert not sandbox.only_missing_close(GOOD) and not sandbox.only_missing_close("sin formato")
    client = FakeClient()
    msgs = [asst("search_docs", query="a"), tool("target"), asst("respond", text="ok")]
    agent = FakeAgent(client, [("answered", msgs, [no_close, GOOD])])
    case = {"id": "eval:target", "kind": "question", "user": "J", "roles": ["runner"], "date": DATE,
            "target_section": "target", "turns": [{"text": "q", "expect": "answered"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["syntax_ok"] is False and r["syntax_lenient_ok"] is True and not r["success"]
    assert r["raw_outputs"] == 2 and r["raw_missing_close"] == 1 and r["raw_bad"] == 1


def test_refusal_soft_then_hard_and_syntax_counts_retries():
    client = FakeClient()
    agent = FakeAgent(client, [
        ("refused", [asst("refuse", message="no", close_chat=False)], ["sin formato", GOOD]),
        ("closed", [asst("refuse", message="chau", close_chat=True)], [GOOD]),
    ])
    case = {"id": "refusals:x", "kind": "refusals", "user": "J", "roles": ["runner"], "date": DATE,
            "target_section": None,
            "turns": [{"text": "a", "expect": "refused"}, {"text": "b", "expect": "closed"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["tool_ok"] and r["close_chat_ok"] and r["retrieval_hit"] is None
    assert r["syntax_ok"] is False and r["success"] is False  # el primer intento crudo no parseó


def test_refusal_closing_too_early_fails():
    client = FakeClient()
    agent = FakeAgent(client, [("closed", [asst("refuse", message="no", close_chat=True)], [GOOD])])
    case = {"id": "refusals:x", "kind": "refusals", "user": "J", "roles": ["runner"], "date": DATE,
            "target_section": None,
            "turns": [{"text": "a", "expect": "refused"}, {"text": "b", "expect": "closed"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["close_chat_ok"] is False and r["tool_ok"] is False and not r["success"]


def test_undocumented_must_search_before_answering():
    client = FakeClient()
    agent = FakeAgent(client, [("answered", [asst("respond", text="no encontré")], [GOOD])])
    case = {"id": "no_documentadas:c", "kind": "no_documentadas", "user": "J", "roles": ["runner"],
            "date": DATE, "target_section": None, "turns": [{"text": "a", "expect": "answered"}]}
    r = sandbox.run_case(agent, client, case)
    assert r["tool_ok"] is False and not r["success"]


def test_summary():
    rows = [
        {"kind": "question", "success": True, "retrieval_hit": True, "retrieval_hit_first": True, "tool_ok": True,
         "close_chat_ok": None, "syntax_ok": True, "turns": [{"iterations": 2, "iterations_ok": 2}]},
        {"kind": "refusals", "success": False, "retrieval_hit": None, "retrieval_hit_first": None,
         "tool_ok": False, "close_chat_ok": False, "syntax_ok": True,
         "turns": [{"iterations": 1, "iterations_ok": 0}]},
    ]
    s = sandbox.summarize(rows)
    assert s["success"] == {"ok": 1, "n": 2, "rate": 0.5}
    assert s["retrieval_hit_within_3"]["n"] == 1 and s["close_chat_ok"]["ok"] == 0
    assert s["tool_ok_per_iteration"] == {"ok": 2, "n": 3, "rate": 0.6667}


def test_summary_counts_raw_outputs_and_lenient_syntax():
    rows = [
        {"kind": "question", "success": False, "syntax_ok": False, "syntax_lenient_ok": True,
         "raw_outputs": 3, "raw_bad": 1, "raw_missing_close": 1, "turns": []},
        {"kind": "question", "success": False, "syntax_ok": False, "syntax_lenient_ok": False,
         "raw_outputs": 2, "raw_bad": 2, "raw_missing_close": 1, "turns": []},
    ]
    s = sandbox.summarize(rows)
    assert s["syntax_lenient_ok"] == {"ok": 1, "n": 2, "rate": 0.5}
    assert s["raw_outputs"] == {"n": 5, "bad": 3, "missing_close": 2}


def test_engine_recorder_keeps_raw_outputs():
    from paceron_engine.clients import Completion
    from rag_sdft_01.sandbox import EngineRecorder

    class Fake:
        def complete(self, messages, **kw):
            return Completion("<thinking>x</thinking>", 5, 7, None, "rag")

        def healthy(self):
            return True

    rec = EngineRecorder(Fake())
    out = rec.complete([{"role": "user", "content": "hola"}], max_tokens=10, temperature=0.0)
    assert out.text == "<thinking>x</thinking>" and rec.raw_outputs == [out.text] and rec.tokens_out == 7
    assert rec.healthy()
