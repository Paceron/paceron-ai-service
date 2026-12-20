import pytest
import torch

pytest.importorskip("peft")

from rag_sdft_01.config import Config  # noqa: E402
from rag_sdft_01.model import Adapters, stop_token_ids  # noqa: E402


def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg)


@pytest.fixture
def adapters():
    cfg = Config(device="cpu", load_in_4bit=False, lora_r=4, lora_alpha=8, max_new_tokens=8, max_model_len=64)
    return Adapters(tiny_qwen(), cfg)


def lora(a, adapter, kind):
    return {n.replace(f".{adapter}.", "."): p for n, p in a.lora_params if f".{adapter}." in n and kind in n}


def test_teacher_starts_equal_and_only_student_b_is_trainable(adapters):
    a = adapters
    for kind in ("lora_A", "lora_B"):
        s, t = lora(a, "default", kind), lora(a, "teacher", kind)
        assert s.keys() == t.keys()
        assert all(torch.equal(s[k], t[k]) for k in s)
    trainable = {n for n, p in a.lora_params if p.requires_grad}
    assert trainable and all(".default." in n and "lora_B" in n for n in trainable)


def test_switching_adapters_keeps_lora_fa_policy(adapters):
    # peft.set_adapter vuelve entrenable al adapter activo entero; use() tiene que reponer la política.
    adapters.use("teacher")
    adapters.use("default")
    trainable = {n for n, p in adapters.lora_params if p.requires_grad}
    assert all(".default." in n and "lora_B" in n for n in trainable)
    assert len(adapters.ema_pairs) == len(trainable)


def test_ema_moves_teacher_b_towards_student(adapters):
    a = adapters
    with torch.no_grad():
        for p in a.trainable_parameters():
            p.add_(1.0)
    a.ema_update(0.9)
    s, t = lora(a, "default", "lora_B"), lora(a, "teacher", "lora_B")
    for k in s:
        assert torch.allclose(t[k], 0.1 * s[k])
    sa, ta = lora(a, "default", "lora_A"), lora(a, "teacher", "lora_A")
    assert all(torch.equal(sa[k], ta[k]) for k in sa)  # A nunca cambia


def test_base_equals_student_at_start_and_differs_after_update(adapters):
    a = adapters
    ids = torch.tensor([[1, 2, 3, 4]])
    a.use("default")
    with torch.no_grad():
        student = a.model(input_ids=ids).logits
        with a.base():
            base = a.model(input_ids=ids).logits
    assert torch.allclose(student, base)  # B arranca en cero
    with torch.no_grad():
        for p in a.trainable_parameters():
            p.add_(0.5)
        moved = a.model(input_ids=ids).logits
    assert not torch.allclose(moved, base)


def test_fingerprint_changes_only_with_student_weights(adapters):
    a = adapters
    fp = a.fingerprint()
    a.use("teacher")
    a.use("default")
    assert a.fingerprint() == fp
    with torch.no_grad():
        a.trainable_parameters()[0].add_(1.0)
    assert a.fingerprint() != fp


def test_stop_ids_follow_generation_config(adapters):
    class Tok:
        eos_token_id = 9

        def convert_tokens_to_ids(self, t):
            return 7

    m = adapters.model
    m.generation_config.eos_token_id = [5, 6]
    assert stop_token_ids(m, Tok()) == [5, 6]
    m.generation_config.eos_token_id = None
    assert stop_token_ids(m, Tok()) == [7, 9]


def _qwen_like_defaults():
    """Modelo chico con los defaults que trae el generation_config de Qwen (penalty y top_k)."""
    model = tiny_qwen().eval()
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = True, 0.7, 0.8, 2, 1.5
    return model


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_sampling_kwargs_ignore_the_models_generation_config(temperature):
    from rag_sdft_01.model import sampling_kwargs

    model = _qwen_like_defaults()
    ids = torch.tensor([[1, 2, 3, 1, 2, 3]])
    torch.manual_seed(0)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, pad_token_id=0,
                         output_scores=True, output_logits=True, return_dict_in_generate=True,
                         **sampling_kwargs(temperature, 1.0))
    for logits, scores in zip(out.logits, out.scores):
        expected = logits if temperature <= 0 else logits / temperature
        # Sin penalización por repetición y sin top_k: los scores son los logits (escalados por la temperatura).
        assert torch.allclose(scores, expected, atol=1e-5)


def test_only_the_lm_head_goes_to_float32_and_it_takes_bf16_inputs():
    from rag_sdft_01.model import fp32_lm_head

    class Tiny(torch.nn.Module):
        def __init__(self, tied):
            super().__init__()
            self.emb = torch.nn.Embedding(10, 4).to(torch.bfloat16)
            self.head = torch.nn.Linear(4, 10, bias=False).to(torch.bfloat16)
            if tied:
                self.head.weight = self.emb.weight

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.head

    m = Tiny(tied=False)
    assert fp32_lm_head(m) is True
    assert m.head.weight.dtype == torch.float32 and m.emb.weight.dtype == torch.bfloat16
    assert m.head(m.emb(torch.tensor([1, 2]))).dtype == torch.float32  # entra en bf16, los logits salen en fp32
    tied = Tiny(tied=True)
    assert fp32_lm_head(tied) is False and tied.emb.weight.dtype == torch.bfloat16  # atado: no se toca
