from rag_sdft_01.segments import _BYTE_DECODER, _bytes_to_unicode, char_labels, segment_tokens

MSG = ('<thinking>The user asks.</thinking>\n<tool_call>\n'
       '{"name": "search_docs", "arguments": {"query": "pagar cuota"}}\n</tool_call>')


def test_byte_table_is_a_bijection():
    table = _bytes_to_unicode()
    assert len(table) == 256 and len(set(table.values())) == 256
    assert all(_BYTE_DECODER[v] == k for k, v in table.items())


def _label_of(text, labels, sub):
    i = text.index(sub)
    return set(labels[i:i + len(sub)])


def test_char_labels():
    labels = char_labels(MSG)
    assert _label_of(MSG, labels, "The user asks.") == {"thinking"}
    assert _label_of(MSG, labels, "<thinking>") == {"other"}
    assert _label_of(MSG, labels, "search_docs") == {"tool_name"}
    assert _label_of(MSG, labels, "pagar cuota") == {"argument"}
    assert _label_of(MSG, labels, '"arguments"') == {"tool_call_syntax"}
    assert _label_of(MSG, labels, "</tool_call>") == {"tool_call_syntax"}


def test_close_chat_value_is_an_argument():
    msg = '<tool_call>{"name": "refuse", "arguments": {"message": "No.", "close_chat": true}}</tool_call>'
    labels = char_labels(msg)
    assert _label_of(msg, labels, "true") == {"argument"}
    assert _label_of(msg, labels, "No.") == {"argument"}
    assert _label_of(msg, labels, "refuse") == {"tool_name"}


def test_segment_tokens_majority_and_multibyte():
    text = '<thinking>¿Cuánto?</thinking>'
    raw = text.encode("utf-8")
    # cortamos en bytes arbitrarios, incluso a mitad de "á" (2 bytes)
    cut = raw.index("á".encode()) + 1
    pieces = [raw[:10], raw[10:cut], raw[cut:-11], raw[-11:]]
    assert b"".join(pieces) == raw
    segs = segment_tokens(pieces)
    assert segs == ["other", "thinking", "thinking", "other"]


import pytest  # noqa: E402


@pytest.mark.slow
def test_token_bytes_match_qwen_decode():
    from transformers import AutoTokenizer

    from rag_sdft_01.segments import token_bytes

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    text = MSG.replace("pagar cuota", "¿cómo pagó la cuota? ñandú 🏃") + "<|im_end|>"
    ids = tok(text, add_special_tokens=False)["input_ids"]
    pieces = token_bytes(tok, ids)
    assert b"".join(pieces).decode("utf-8") == tok.decode(ids)
    segs = segment_tokens(pieces)
    assert segs[-1] == "other" and "argument" in segs and "tool_name" in segs and "thinking" in segs
