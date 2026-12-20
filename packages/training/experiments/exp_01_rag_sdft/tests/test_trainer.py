from collections import Counter

from rag_sdft_01.trainer import SDFTTrainer


def test_next_batch_walks_permutations():
    t = SDFTTrainer.__new__(SDFTTrainer)  # solo la lógica de muestreo, sin modelo
    import random

    from rag_sdft_01.config import Config

    t.cfg = Config(queries_per_batch=3, max_new_tokens=8, max_model_len=64)
    t.train_set = [{"id": i} for i in range(5)]
    t.rng, t._order = random.Random(0), []
    seen = [e["id"] for _ in range(5) for e in t.next_batch()]  # 15 = 3 vueltas completas
    for k in range(3):
        assert sorted(seen[5 * k:5 * k + 5]) == [0, 1, 2, 3, 4]
    assert Counter(seen) == {i: 3 for i in range(5)}


def test_eval_at_start_can_be_skipped(tmp_path):
    from types import SimpleNamespace

    from rag_sdft_01.config import Config

    for flag, expected in ((True, [0, 1]), (False, [1])):
        t = SDFTTrainer.__new__(SDFTTrainer)
        t.cfg = Config(steps=1, eval_every=0, eval_at_start=flag, report_every=0, max_new_tokens=8, max_model_len=64)
        t.step, t.report_fn, t.run_dir, t.tok, t.skipped = 0, None, tmp_path, None, Counter()
        seen = []
        t.evaluate = lambda: seen.append(t.step) or {"step": t.step}
        t.train_step = lambda: (setattr(t, "step", t.step + 1), {"step": t.step, "seconds": 1.0})[1]
        t.a = SimpleNamespace(save=lambda *a, **k: None)
        import rag_sdft_01.trainer as tr

        tr_print_eval, tr_print_step = tr.print_eval, tr.print_step
        tr.print_eval, tr.print_step = (lambda s: None), (lambda m, n: None)
        try:
            t.train()
        finally:
            tr.print_eval, tr.print_step = tr_print_eval, tr_print_step
        assert seen == expected


def test_cancel_stops_at_a_safe_point_and_keeps_what_was_done(tmp_path):
    from types import SimpleNamespace

    import rag_sdft_01.trainer as tr
    from rag_sdft_01 import progress
    from rag_sdft_01.config import Config

    t = SDFTTrainer.__new__(SDFTTrainer)
    t.cfg = Config(steps=4, eval_every=0, eval_at_start=False, report_every=0, save_every=0,
                   max_new_tokens=8, max_model_len=64)
    reports, saved, evals = [], [], []
    t.step, t.report_fn, t.run_dir, t.tok, t.skipped = 0, reports.append, tmp_path, None, Counter()
    t.a = SimpleNamespace(save=lambda path, *a, **k: saved.append((path.name, a[-1])))
    t.optimizer = SimpleNamespace(zero_grad=lambda **k: None)
    t.evaluate = lambda: evals.append(t.step) or {"step": t.step}

    def step():
        for _ in range(3):  # ejercicios del paso: entre uno y otro se puede cortar
            t.check_cancel()
            if t.step == 2:
                tr.cancel_handler(t)(15, None)  # llega SIGTERM a mitad del paso 3
        t.step += 1
        return {"step": t.step, "seconds": 1.0}

    t.train_step = step
    tr_print_eval, tr_print_step = tr.print_eval, tr.print_step
    tr.print_eval, tr.print_step = (lambda s: None), (lambda m, n: None)
    try:
        assert t.train() == "cancelada"
    finally:
        tr.print_eval, tr.print_step = tr_print_eval, tr_print_step
    assert t.step == 2  # el paso 3 quedó a medias: no cuenta
    assert saved == [("adapter_step_0002", {"step": 2, "cancelled": True})]
    assert reports == [tmp_path] and evals == []
    assert progress.read(tmp_path)["phase"] == "cancelada"


def test_generate_turns_off_qwen_sampling_defaults():
    from types import SimpleNamespace

    import torch

    from rag_sdft_01.config import Config
    from rag_sdft_01.model import sampling_kwargs

    seen = []

    class Model:
        def eval(self):
            pass

        def generate(self, **kw):
            seen.append(kw)
            return torch.zeros((1, kw["input_ids"].shape[1] + 1), dtype=torch.long)

    t = SDFTTrainer.__new__(SDFTTrainer)
    t.cfg = Config(gen_temperature=0.7, gen_top_p=0.9, max_new_tokens=8, max_model_len=64)
    t.a, t.model, t.stop_ids = SimpleNamespace(use=lambda name: None), Model(), [2]
    t.tok = SimpleNamespace(pad_token_id=0)
    for sample, temp, top_p in ((True, 0.7, 0.9), (False, 0.0, 1.0)):
        t.generate(torch.tensor([[1, 2]]), sample=sample, max_new_tokens=4)
        assert {k: seen[-1][k] for k in sampling_kwargs(temp, top_p)} == sampling_kwargs(temp, top_p)
