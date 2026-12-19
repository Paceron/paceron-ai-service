"""Pérdida SDFT y estadísticas por posición.

La pérdida se calcula por token sobre los MISMOS tokens que generó el student (on-policy, estilo GKD)
y se promedia con pesos por token: así se puede enmascarar o pesar distinto el thinking, el nombre
de la herramienta, los argumentos, etc. Qué divergencia se usa lo elige `loss` en la config:

- forward: KL(teacher ‖ student), la del exp-01. Cubre: castiga no decir lo que el teacher diría.
- reverse: KL(student ‖ teacher). Verifica: castiga decir lo que el teacher no diría.
- mixed:   (1 − loss_mix) · forward + loss_mix · reverse. Con loss_mix = 0.5 es la KL simétrica
           (la de Jeffreys dividida por 2, así la escala queda como la de una sola KL).
- jsd:     Jensen-Shannon generalizada de GKD con β = loss_mix. Acotada (≤ ln 2): más estable.

En las dos, loss_mix va de 0 (se porta como la forward: cubre) a 1 (como la reverse: elige).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def log_probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return F.log_softmax(logits.float() / temperature, dim=-1)


def forward_kl(student_lp: torch.Tensor, teacher_lp: torch.Tensor) -> torch.Tensor:
    """KL(teacher ‖ student) por posición. Entradas: log-probs (n, V). Salida: (n,)."""
    return (teacher_lp.exp() * (teacher_lp - student_lp)).sum(-1)


def reverse_kl(student_lp: torch.Tensor, teacher_lp: torch.Tensor) -> torch.Tensor:
    """KL(student ‖ teacher) por posición. Siempre se registra; entra en la pérdida con reverse o mixed."""
    return (student_lp.exp() * (student_lp - teacher_lp)).sum(-1)


def jsd(student_lp: torch.Tensor, teacher_lp: torch.Tensor, beta: float) -> torch.Tensor:
    """JSD generalizada (GKD): β·KL(teacher ‖ M) + (1−β)·KL(student ‖ M), con M = β·teacher + (1−β)·student."""
    if not 0.0 < beta < 1.0:
        raise ValueError("jsd necesita 0 < beta < 1")
    log_m = torch.logaddexp(teacher_lp + math.log(beta), student_lp + math.log(1 - beta))
    to_m_t = (teacher_lp.exp() * (teacher_lp - log_m)).sum(-1)
    to_m_s = (student_lp.exp() * (student_lp - log_m)).sum(-1)
    return beta * to_m_t + (1 - beta) * to_m_s


LOSSES = ("forward", "reverse", "mixed", "jsd")


def loss_terms(student_lp: torch.Tensor, teacher_lp: torch.Tensor, kind: str,
               mix: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pérdida por posición (n,) y cuánto aporta cada término a esa pérdida (cada uno (n,)).
    Los aportes suman la pérdida: en `mixed`, forward = (1−mix)·KL_f y reverse = mix·KL_r."""
    if kind == "forward":
        f = forward_kl(student_lp, teacher_lp)
        return f, {"forward": f}
    if kind == "reverse":
        r = reverse_kl(student_lp, teacher_lp)
        return r, {"reverse": r}
    if kind == "mixed":
        f = (1 - mix) * forward_kl(student_lp, teacher_lp)
        r = mix * reverse_kl(student_lp, teacher_lp)
        return f + r, {"forward": f, "reverse": r}
    if kind == "jsd":
        j = jsd(student_lp, teacher_lp, mix)
        return j, {"jsd": j}
    raise ValueError(f"loss desconocida {kind!r}: usá una de {LOSSES}")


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
