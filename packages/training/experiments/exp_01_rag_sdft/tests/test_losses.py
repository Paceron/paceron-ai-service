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
