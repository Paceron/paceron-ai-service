import json

from paceron_training.exercises import MAX_THINKING_WORDS, exercises, mentions_earlier_search, thinking_words, trim_turn


def asst(name: str, thinking: str = "I search the docs.", **arguments) -> dict:
    call = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return {"role": "assistant", "content": f"<thinking>{thinking}</thinking>\n<tool_call>\n{call}\n</tool_call>"}


def tool(*ids: str) -> dict:
    return {"role": "tool", "content": "\n".join(f'<doc id="{i}" title="t">x</doc>' for i in ids)}


def user(text: str) -> dict:
    return {"role": "user", "content": f"<context>\n</context>\n<query>\n{text}\n</query>"}


SYSTEM = {"role": "system", "content": "system prompt"}


def test_one_exercise_per_assistant_message():
    turn1 = [user("sandía?"), asst("refuse", message="no", close_chat=False)]
    turn2 = [user("corea?"), asst("refuse", message="chau", close_chat=True)]
    out = exercises(SYSTEM, [turn1, turn2])
    assert len(out) == 2
    assert out[0]["prefix"] == [SYSTEM, turn1[0]]
    assert out[0]["demo"] == turn1[1]
    # El segundo ejercicio ve toda la conversación anterior como prefijo.
    assert out[1]["prefix"] == [SYSTEM, *turn1, turn2[0]]
    assert out[1]["demo"] == turn2[1]


def test_search_then_respond_gives_two_exercises():
    turn = [user("cuota?"), asst("search_docs", query="pagar cuota"), tool("pagos-cuota-corredor"), asst("respond", text="Entrá…")]
    out = exercises(SYSTEM, [turn])
    assert [e["demo"] for e in out] == [turn[1], turn[3]]
    assert out[1]["prefix"] == [SYSTEM, *turn[:3]]


def test_trim_keeps_only_the_search_that_found_the_target():
    turn = [
        user("equipo oculto?"),
        asst("search_docs", query="a"), tool("equipos-invitar", "equipos-crear"),
        asst("search_docs", query="b"), tool("equipos-editar", "equipos-solicitudes"),
        asst("respond", text="Tocá Editar equipo"),
    ]
    trimmed, edited = trim_turn(turn, target="equipos-editar", found=True)
    assert edited
    assert trimmed == [turn[0], turn[3], turn[4], turn[5]]


def test_trim_keeps_the_last_hit_when_several_found_it():
    turn = [
        user("q"),
        asst("search_docs", query="a"), tool("s1"),
        asst("search_docs", query="b"), tool("s1", "s2"),
        asst("respond", text="r"),
    ]
    trimmed, _ = trim_turn(turn, target="s1", found=True)
    assert trimmed == [turn[0], turn[3], turn[4], turn[5]]


def test_trim_keeps_every_attempt_when_nothing_was_found():
    turn = [
        user("colores?"),
        asst("search_docs", query="a"), tool("x"),
        asst("search_docs", query="b"), tool("y"),
        asst("respond", text="No encontré"),
    ]
    trimmed, edited = trim_turn(turn, target=None, found=False)
    assert not edited
    assert trimmed == turn


def test_single_search_is_untouched():
    turn = [user("q"), asst("search_docs", query="a"), tool("s1"), asst("respond", text="r")]
    trimmed, edited = trim_turn(turn, target="s1", found=True)
    assert not edited
    assert trimmed == turn


def test_flags_thinking_that_mentions_an_earlier_search():
    assert mentions_earlier_search("The previous search did not show it. I search again with other words.")
    assert mentions_earlier_search("The results still don't mention editing the team.")
    assert not mentions_earlier_search("The trainer wants to hide the team. I search the docs for team settings.")


def test_thinking_word_limit_matches_prompt():
    assert MAX_THINKING_WORDS == 120
    assert thinking_words(asst("respond", thinking="one two three", text="x")) == 3
