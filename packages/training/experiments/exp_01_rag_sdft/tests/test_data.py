from rag_sdft_01.data import DEMO_TEMPLATE, sandbox_cases, split_by_trace, student_messages, teacher_messages, trace_id

SYSTEM = {"role": "system", "content": "sys"}


def ex(eid, demo="<thinking>x</thinking>\n<tool_call>{}</tool_call>"):
    return {"id": eid, "source": eid.split(":")[0], "prefix": [SYSTEM, {"role": "user", "content": "q"}],
            "demo": {"role": "assistant", "content": demo}}


def test_trace_id_drops_exercise_index():
    assert trace_id("eval:cuenta-perfil:1") == "eval:cuenta-perfil"
    assert trace_id("refusals:spam:2") == "refusals:spam"


def test_split_keeps_traces_together_and_stratifies():
    items = [ex(f"eval:s{i}:{k}") for i in range(20) for k in range(2)]
    items += [ex(f"refusals:r{i}:{k}") for i in range(6) for k in range(2)]
    items += [ex("no_documentadas:colores:0"), ex("no_documentadas:colores:1")]
    train, held = split_by_trace(items, 0.15, seed=1)
    tr, he = {trace_id(e["id"]) for e in train}, {trace_id(e["id"]) for e in held}
    assert not tr & he
    assert len(train) + len(held) == len(items)
    assert sum(t.startswith("eval:") for t in he) == 3
    assert sum(t.startswith("refusals:") for t in he) == 1
    # una fuente con menos de 3 trazas va entera a entrenamiento
    assert "no_documentadas:colores" in tr


def test_split_is_deterministic():
    items = [ex(f"eval:s{i}:0") for i in range(30)]
    assert split_by_trace(items, 0.2, 7) == split_by_trace(items, 0.2, 7)


def test_student_sees_prefix_only_and_teacher_sees_demo():
    e = ex("eval:a:0", demo="DEMO")
    assert student_messages(e) == e["prefix"]
    t = teacher_messages(e, "extra_user")
    assert t[:-1] == e["prefix"]
    assert t[-1] == {"role": "user", "content": DEMO_TEMPLATE.format(demo="DEMO")}
    s = teacher_messages(e, "system")
    assert len(s) == len(e["prefix"]) and "DEMO" in s[0]["content"] and s[1:] == e["prefix"][1:]
    assert "DEMO" not in str(student_messages(e))


def test_sandbox_cases_use_held_traces_and_untrained_questions():
    questions = [
        {"section": "a", "user": "J", "roles": ["runner"], "date": "d", "pregunta": "qa"},  # apartada
        {"section": "b", "user": "J", "roles": ["runner"], "date": "d", "pregunta": "qb"},  # entrenada
        {"section": "c", "user": "J", "roles": ["runner"], "date": "d", "pregunta": "qc"},  # sin traza
    ]
    scenarios = {"refusals": [
        {"id": "spam", "user": "M", "roles": ["runner"], "date": "d",
         "turns": [{"text": "t1", "expect": "refused"}, {"text": "t2", "expect": "closed"}]},
        {"id": "cine", "user": "M", "roles": ["runner"], "date": "d", "turns": [{"text": "x", "expect": "refused"}]},
    ], "no_documentadas": [
        {"id": "reloj", "user": "M", "roles": ["runner"], "date": "d", "turns": [{"text": "x", "expect": "answered"}]},
    ]}
    cases = sandbox_cases({"eval:a", "refusals:spam"}, {"eval:b", "refusals:cine"}, questions, scenarios)
    ids = [c["id"] for c in cases]
    assert ids == ["eval:a", "eval:c", "refusals:spam", "no_documentadas:reloj"]  # cine se entrena
    assert cases[0]["target_section"] == "a" and cases[0]["turns"] == [{"text": "qa", "expect": "answered"}]
    assert cases[2]["target_section"] is None and [t["expect"] for t in cases[2]["turns"]] == ["refused", "closed"]


def test_extra_sections_widen_the_valid_targets_of_a_case():
    from rag_sdft_01.data import with_extra_sections

    cases = [{"id": "eval:a", "target_section": "a"}, {"id": "eval:b", "target_section": "b"},
             {"id": "refusals:x", "target_section": None}]
    out = with_extra_sections(cases, {"a": ["a2", "a"]})
    assert out[0]["target_sections"] == ["a", "a2"]
    assert out[1]["target_sections"] == ["b"] and out[2]["target_sections"] == []


def test_refresh_system_replaces_only_the_system_message():
    from rag_sdft_01.run import refresh_system

    ex = {"prefix": [{"role": "system", "content": "viejo"}, {"role": "user", "content": "hola"}], "demo": {"content": "d"}}
    refresh_system([ex], "nuevo")
    assert ex["prefix"][0]["content"] == "nuevo" and ex["prefix"][1]["content"] == "hola" and ex["demo"]["content"] == "d"
