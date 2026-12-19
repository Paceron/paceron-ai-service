"""Pérdida SDFT y estadísticas por posición.

Pérdida: KL forward por token, KL(teacher ‖ student), sobre los MISMOS tokens que generó el student
(on-policy, estilo GKD, igual que exp-01). Se promedia con pesos por token: así se puede enmascarar
o pesar distinto el thinking, el nombre de la herramienta, los argumentos, etc.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def log_probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return F.log_softmax(logits.float() / temperature, dim=-1)


def forward_kl(student_lp: torch.Tensor, teacher_lp: torch.Tensor) -> torch.Tensor:
    """KL(teacher ‖ student) por posición. Entradas: log-probs (n, V). Salida: (n,)."""
    return (teacher_lp.exp() * (teacher_lp - student_lp)).sum(-1)


def reverse_kl(student_lp: torch.Tensor, teacher_lp: torch.Tensor) -> torch.Tensor:
    """KL(student ‖ teacher) por posición: solo para registro (no entra en la pérdida)."""
    return (student_lp.exp() * (student_lp - teacher_lp)).sum(-1)


def entropy(lp: torch.Tensor) -> torch.Tensor:
    return -(lp.exp() * lp).sum(-1)


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor | None:
    total = weights.sum()
    if total.item() <= 0:
        return None
    return (values * weights).sum() / total


def token_weights(segments: list[str], segment_weights: dict[str, float], skip_first: int = 0) -> torch.Tensor:
    w = torch.tensor([float(segment_weights.get(s, 1.0)) for s in segments])
    if skip_first > 0:
        w[:skip_first] = 0.0
    return w


@torch.no_grad()
def position_stats(student_lp: torch.Tensor, teacher_lp: torch.Tensor, gen_ids: torch.Tensor,
                   top_k: int) -> dict[str, torch.Tensor]:
    """Todo lo que se registra por posición (en CPU): KL forward y reverse, log-prob del token generado
    bajo cada modelo, entropías y top-k de cada uno."""
    s, t = student_lp.detach(), teacher_lp.detach()
    idx = gen_ids.view(-1, 1)
    s_top = s.topk(top_k, dim=-1)
    t_top = t.topk(top_k, dim=-1)
    return {
        "kl": forward_kl(s, t).cpu(),
        "rkl": reverse_kl(s, t).cpu(),
        "lp_s": s.gather(-1, idx).squeeze(-1).cpu(),
        "lp_t": t.gather(-1, idx).squeeze(-1).cpu(),
        "h_s": entropy(s).cpu(),
        "h_t": entropy(t).cpu(),
        "top_s_ids": s_top.indices.cpu(),
        "top_s_p": s_top.values.exp().cpu(),
        "top_t_ids": t_top.indices.cpu(),
        "top_t_p": t_top.values.exp().cpu(),
    }
