"""Paso 2: pruebas fail-fast en la máquina donde se va a entrenar (como las de exp-01). Si algo falla,
no tiene sentido lanzar el entrenamiento.

    python -m uv run --no-sync python packages/training/experiments/exp_01_rag_sdft/step_02_smoke.py

1. Datos del paso 1 presentes y sin ejercicios que no entren.
2. Adapters: teacher = student al arrancar, solo las B del student entrenables (LoRA-FA), y sigue así
   después de cambiar de adapter (peft destraba la A en set_adapter).
3. Student sin entrenar = modelo base (B arranca en cero).
4. La demostración le llega al teacher: puntuando la demo como si fuera la generación, el teacher le
   da mucha más probabilidad que el student. Si no, el teacher no está viendo la demo.
5. Dos pasos reales de entrenamiento: pérdida finita, se mueven las B del student, el teacher se mueve
   por EMA, las A no cambian, la guardia on-policy no salta.
6. Evaluación de punta a punta: gradings de 2 ejercicios apartados + 2 casos del sandbox con el
   agente RAG real.
7. Registros legibles y reporte HTML.
Todo se escribe en <output_dir>/runs/_smoke-<fecha>/ (se puede borrar).
"""

import math
import time

import torch

from rag_sdft_01 import grading_log as glog
from rag_sdft_01.data import encode, student_messages, teacher_messages
from rag_sdft_01.losses import log_probs
from rag_sdft_01.model import Adapters, load_backbone
from rag_sdft_01.report import build_report
from rag_sdft_01.run import config_from, load_split, new_run_dir, parser, set_seed
from rag_sdft_01.trainer import SDFTTrainer


def title(n: int, text: str) -> None:
    print(f"\n{'=' * 60}\nPRUEBA {n}/7: {text}\n{'=' * 60}", flush=True)


def lora(a, adapter: str, kind: str) -> dict:
    return {n.replace(f".{adapter}.", "."): p.detach().clone() for n, p in a.lora_params if f".{adapter}." in n and kind in n}


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--smoke-max-new-tokens", type=int, default=96,
                    help="tope de generación solo para que la prueba sea rápida")
    args = ap.parse_args()
    from datetime import datetime

    args.overrides = [*args.overrides, f"run_name=_smoke-{datetime.now():%Y%m%d-%H%M%S}", "steps=2",
                      "queries_per_batch=2", "warmup_steps=1", "eval_exercises_limit=2", "sandbox_limit=2",
                      "report_every=0", "save_every=0"]
    cfg = config_from(args)
    cfg.max_new_tokens = min(cfg.max_new_tokens, args.smoke_max_new_tokens)
    set_seed(cfg.seed)

    title(1, "datos")
    train, held, cases = load_split(cfg)
    assert train and held and cases, "faltan ejercicios o casos"
    print(f"✅ {len(train)} ejercicios de entrenamiento · {len(held)} de evaluación · {len(cases)} casos de sandbox")

    title(2, "adapters y LoRA-FA")
    t0 = time.time()
    model, tok = load_backbone(cfg)
    a = Adapters(model, cfg)
    print(f"   modelo cargado en {time.time() - t0:.0f}s")
    for kind in ("lora_A", "lora_B"):
        s, t = lora(a, "default", kind), lora(a, "teacher", kind)
        assert s.keys() == t.keys() and all(torch.equal(s[k], t[k]) for k in s), f"{kind} del teacher ≠ student"
    a.use("teacher")
    a.use("default")
    trainable = [n for n, p in a.lora_params if p.requires_grad]
    assert trainable and all(".default." in n and ("lora_B" in n or not cfg.freeze_a) for n in trainable), \
        "hay parámetros entrenables que no son las B del student"
    print(f"✅ teacher = student · {len(trainable)} tensores entrenables, todos B del student")

    title(3, "student sin entrenar = modelo base")
    ex = held[0]
    ids = torch.tensor([encode(tok, student_messages(ex))], device=cfg.device)
    with torch.no_grad():
        a.use("default")
        model_out = a.model(input_ids=ids[:, -64:]).logits.float()
        with a.base():
            base_out = a.model(input_ids=ids[:, -64:]).logits.float()
    diff = (model_out - base_out).abs().max().item()
    assert diff < 1e-3, f"el student sin entrenar difiere del base ({diff})"
    print(f"✅ diferencia máxima de logits {diff:.2e}")

    title(4, "el teacher ve la demostración")
    demo_ids = torch.tensor(tok(ex["demo"]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"], device=cfg.device)
    t_ids = torch.tensor([encode(tok, teacher_messages(ex, cfg.demo_placement))], device=cfg.device)
    trainer = SDFTTrainer(a, tok, cfg, train, held, cases, new_run_dir(cfg), report_fn=None)
    with torch.no_grad():
        a.use("default")
        s_lp = log_probs(trainer._logits(ids, demo_ids)).gather(-1, demo_ids.view(-1, 1)).mean().item()
        a.use("teacher")
        t_lp = log_probs(trainer._logits(t_ids, demo_ids)).gather(-1, demo_ids.view(-1, 1)).mean().item()
        a.use("default")
    print(f"   log-prob media de la demo: student {s_lp:.3f} · teacher {t_lp:.3f}")
    assert t_lp > s_lp + 0.2, "el teacher no le da más probabilidad a la demo: ¿le llega la demostración?"
    print("✅ el teacher copia la demostración mucho mejor que el student")

    title(5, "dos pasos de entrenamiento")
    b0, tb0, a0 = lora(a, "default", "lora_B"), lora(a, "teacher", "lora_B"), lora(a, "default", "lora_A")
    for _ in range(2):
        m = trainer.train_step()
        print(f"   paso {m['step']}: loss={m['loss']} ({cfg.loss}: {m['loss_parts']}) KL={m['kl_mean']} "
              f"KLr={m['rkl_mean']} válidos={m['valid']}/{m['batch']} "
              f"|g|={m['grad_norm']} {m['seconds']}s VRAM={m['vram_max_gb']}GB")
        assert m["valid"] > 0, "ningún ejercicio válido en el paso"
        assert m["loss"] is not None and math.isfinite(m["loss"]) and m["loss"] >= 0, "pérdida inválida"
        assert abs(sum(m["loss_parts"].values()) - m["loss"]) < 1e-3, "los aportes no suman la pérdida"
        glog.append_jsonl(trainer.run_dir / "steps.jsonl", m)
    b1, tb1, a1 = lora(a, "default", "lora_B"), lora(a, "teacher", "lora_B"), lora(a, "default", "lora_A")
    assert any(not torch.equal(b0[k], b1[k]) for k in b0), "las B del student no se movieron"
    assert any(not torch.equal(tb0[k], tb1[k]) for k in tb0), "el teacher no se movió por EMA"
    assert all(torch.equal(a0[k], a1[k]) for k in a0) or not cfg.freeze_a, "las A cambiaron con LoRA-FA"
    print("✅ se mueven las B del student y el teacher; las A quedan fijas")

    title(6, "evaluación de punta a punta (ejercicios + sandbox)")
    summary = trainer.evaluate()
    e = summary["exercises"]
    assert e["n"] > 0 and math.isfinite(e["kl_mean"]) and e["drift_kl"] >= 0, f"evaluación rara: {e}"
    sb = summary["sandbox"]
    assert sb["cases"] == min(2, len(cases)), f"sandbox incompleto: {sb}"
    print(f"✅ ejercicios: {e}")
    print(f"✅ sandbox: éxito {sb['success']} · sección ≤3 {sb['retrieval_hit_within_3']} · herramienta {sb['tool_ok']}")

    title(7, "registros y reporte")
    tr = list(glog.read_gz(trainer.run_dir / "gradings_train.jsonl.gz"))
    ev = list(glog.read_gz(trainer.run_dir / "gradings_eval.jsonl.gz"))
    assert tr and ev, "no se escribieron gradings"
    p = tr[0]["positions"][0]
    assert len(p["top_s"]) == cfg.log_top_k and len(p["top_t"]) == cfg.log_top_k
    report = build_report(trainer.run_dir)
    print(f"✅ {len(tr)} gradings de entrenamiento, {len(ev)} de evaluación · reporte {report}")
    print(f"\n{'=' * 60}\n🟢 TODAS LAS PRUEBAS PASARON: listo para step_03_train.py\n{'=' * 60}")


if __name__ == "__main__":
    main()
