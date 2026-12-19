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
