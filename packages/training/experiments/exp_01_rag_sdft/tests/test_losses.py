import torch

from rag_sdft_01.losses import forward_kl, log_probs, position_stats, reverse_kl, token_weights, weighted_mean


def test_kl_is_zero_for_equal_distributions_and_positive_otherwise():
    torch.manual_seed(0)
    a = log_probs(torch.randn(4, 11))
    b = log_probs(torch.randn(4, 11))
    assert torch.allclose(forward_kl(a, a), torch.zeros(4), atol=1e-6)
    assert (forward_kl(a, b) > 0).all() and (reverse_kl(a, b) > 0).all()


def test_forward_kl_is_teacher_to_student():
    s = torch.log(torch.tensor([[0.5, 0.5]]))
    t = torch.log(torch.tensor([[0.9, 0.1]]))
    expected = 0.9 * torch.log(torch.tensor(0.9 / 0.5)) + 0.1 * torch.log(torch.tensor(0.1 / 0.5))
    assert torch.allclose(forward_kl(s, t), expected.view(1), atol=1e-6)


def test_gradient_flows_only_through_student():
    s_logits = torch.randn(3, 5, requires_grad=True)
    t_logits = torch.randn(3, 5)
    loss = forward_kl(log_probs(s_logits), log_probs(t_logits)).mean()
    loss.backward()
    assert s_logits.grad is not None and s_logits.grad.abs().sum() > 0


def test_weights_mask_segments_and_skip_first():
    w = token_weights(["other", "thinking", "argument", "thinking"], {"thinking": 0.0, "argument": 2.0}, skip_first=1)
    assert w.tolist() == [0.0, 0.0, 2.0, 0.0]
    v = torch.tensor([1.0, 5.0, 3.0, 7.0])
    assert weighted_mean(v, w).item() == 3.0
    assert weighted_mean(v, torch.zeros(4)) is None


def test_position_stats():
    torch.manual_seed(1)
    s, t = log_probs(torch.randn(6, 20)), log_probs(torch.randn(6, 20))
    ids = torch.tensor([0, 3, 5, 7, 9, 19])
    st = position_stats(s, t, ids, top_k=10)
    assert st["top_s_ids"].shape == (6, 10) and st["top_t_p"].shape == (6, 10)
    assert torch.allclose(st["lp_s"], s[torch.arange(6), ids])
    assert (st["top_s_p"][:, :-1] >= st["top_s_p"][:, 1:]).all()
    assert torch.allclose(st["kl"], forward_kl(s, t))


def test_loss_terms_parts_add_up_and_mixed_is_symmetric_half():
    import math

    import pytest

    from rag_sdft_01.losses import jsd, loss_terms

    torch.manual_seed(2)
    s, t = log_probs(torch.randn(5, 9)), log_probs(torch.randn(5, 9))
    f, r = forward_kl(s, t), reverse_kl(s, t)
    loss, parts = loss_terms(s, t, "mixed", 0.5)
    assert set(parts) == {"forward", "reverse"}
    assert torch.allclose(parts["forward"] + parts["reverse"], loss)
    assert torch.allclose(loss, 0.5 * (f + r))  # KL simétrica / 2
    assert torch.allclose(loss_terms(s, t, "mixed", 0.0)[0], f)  # 0 = forward, 1 = reverse
    assert torch.allclose(loss_terms(s, t, "mixed", 1.0)[0], r)
    assert torch.allclose(loss_terms(s, t, "forward", 0.5)[0], f)
    assert torch.allclose(loss_terms(s, t, "reverse", 0.5)[0], r)
    j, jp = loss_terms(s, t, "jsd", 0.5)
    assert set(jp) == {"jsd"} and (j > 0).all() and (j <= math.log(2) + 1e-6).all()
    assert torch.allclose(jsd(s, s, 0.3), torch.zeros(5), atol=1e-6)
    with pytest.raises(ValueError):
        loss_terms(s, t, "otra", 0.5)
    with pytest.raises(ValueError):
        jsd(s, t, 1.0)


def test_reverse_term_gets_gradient_too():
    s_logits = torch.randn(3, 5, requires_grad=True)
    from rag_sdft_01.losses import loss_terms

    _, parts = loss_terms(log_probs(s_logits), log_probs(torch.randn(3, 5)), "mixed", 0.5)
    parts["reverse"].mean().backward()
    assert s_logits.grad.abs().sum() > 0
