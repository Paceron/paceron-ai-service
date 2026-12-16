from paceron_common.tokens import count_messages, count_tokens


def test_count_tokens_hola():
    assert 1 <= count_tokens("hola") < 5


def test_count_messages_adds_overhead():
    msgs = [{"role": "system", "content": "hola"}, {"role": "user", "content": "chau"}]
    assert count_messages(msgs) == count_tokens("hola") + count_tokens("chau") + 8
