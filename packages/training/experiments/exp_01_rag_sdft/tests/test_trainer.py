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


class BatchModel:
    """Model.generate falso: devuelve, por fila, el prompt (tal cual llegó, con padding) + lo pedido."""

    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def eval(self):
        pass

    def generate(self, **kw):
        import torch

        self.calls.append(kw)
        ids = kw["input_ids"]
        if isinstance(self.outputs, dict):  # la salida depende del prompt (su último token): prueba el reordenamiento
            rows = [self.outputs[int(r[-1])] for r in ids]
        else:
            rows = [self.outputs.pop(0) for _ in range(ids.shape[0])]
        width = max(len(r) for r in rows)
        pad = kw["pad_token_id"]
        new = torch.tensor([r + [pad] * (width - len(r)) for r in rows], dtype=torch.long)
        return torch.cat([ids, new], dim=1)


def _batch_trainer(outputs, gen_batch_size=0, gen_batch_tokens=0):
    from types import SimpleNamespace

    from rag_sdft_01.config import Config

    t = SDFTTrainer.__new__(SDFTTrainer)
    t.cfg = Config(gen_batch_size=gen_batch_size, gen_batch_tokens=gen_batch_tokens, gen_prefill_chunk=0,
                   max_new_tokens=8, max_model_len=64)
    t.a, t.model, t.stop_ids = SimpleNamespace(use=lambda name: None), BatchModel(outputs), [2, 9]
    t.tok = SimpleNamespace(pad_token_id=9)  # en Qwen el pad (<|endoftext|>) también es un stop
    t.device = "cpu"
    return t


def test_generate_batch_left_pads_and_cuts_each_row_at_its_first_stop():
    import torch

    t = _batch_trainer({1: [5, 2], 3: [7, 8, 6, 6], 4: [4, 9]})
    prompts = [torch.tensor([[1, 1, 1]]), torch.tensor([[3]]), torch.tensor([[1, 4]])]
    gens = t.generate_batch(prompts, sample=True, max_new_tokens=4)
    call = t.model.calls[0]
    assert len(t.model.calls) == 1  # una sola llamada para todo el paso
    # Ordenados de más largo a más corto, con padding a la izquierda.
    assert call["input_ids"].tolist() == [[1, 1, 1], [9, 1, 4], [9, 9, 3]]
    assert call["attention_mask"].tolist() == [[1, 1, 1], [0, 1, 1], [0, 0, 1]]
    # Vuelven en el orden de los prompts, sin el relleno de las que terminaron antes.
    assert [g.tolist() for g in gens] == [[5, 2], [7, 8, 6, 6], [4, 9]]


def test_generate_batch_splits_in_chunks_of_gen_batch_size():
    import torch

    t = _batch_trainer([[5, 2], [6, 2], [7, 2]], gen_batch_size=2)
    gens = t.generate_batch([torch.tensor([[1]])] * 3, sample=False, max_new_tokens=4)
    assert [c["input_ids"].shape[0] for c in t.model.calls] == [2, 1]
    assert [g.tolist() for g in gens] == [[5, 2], [6, 2], [7, 2]]


def test_plan_chunks_groups_by_length_under_the_token_cap():
    from rag_sdft_01.trainer import plan_chunks

    lengths = [3000, 1500, 2900, 1450, 3100]
    # tope 3 × (3100 + 1000): entran los tres largos juntos; los cortos, en otra tanda
    assert plan_chunks(lengths, max_rows=0, max_tokens=3 * 4100, new_tokens=1000) == [[4, 0, 2], [1, 3]]
    assert plan_chunks(lengths, max_rows=0, max_tokens=0, new_tokens=1000) == [[4, 0, 2, 1, 3]]  # sin tope
    assert plan_chunks(lengths, max_rows=2, max_tokens=0, new_tokens=1000) == [[4, 0], [2, 1], [3]]
    # un prompt que ya solo pasa el tope va igual, en su propia tanda
    assert plan_chunks([9000, 100], max_rows=0, max_tokens=5000, new_tokens=0) == [[0], [1]]
    assert plan_chunks([], max_rows=0, max_tokens=100, new_tokens=0) == []


def test_generate_batch_respects_the_token_cap_and_keeps_the_order():
    import torch

    t = _batch_trainer({1: [5, 2], 3: [6, 2], 4: [7, 2]}, gen_batch_tokens=2 * (3 + 4))
    prompts = [torch.tensor([[1]]), torch.tensor([[2, 2, 3]]), torch.tensor([[2, 2, 4]])]
    gens = t.generate_batch(prompts, sample=False, max_new_tokens=4)
    assert [c["input_ids"].tolist() for c in t.model.calls] == [[[2, 2, 3], [2, 2, 4]], [[1]]]
    assert [g.tolist() for g in gens] == [[5, 2], [6, 2], [7, 2]]
    assert t.last_gen_chunks == [2, 1]


def test_generate_batch_processes_the_prompt_in_chunks_only_if_asked():
    import torch

    from rag_sdft_01.config import Config

    t = _batch_trainer([[5, 2], [6, 2]])
    t.generate_batch([torch.tensor([[1]])], sample=False, max_new_tokens=4)
    assert "prefill_chunk_size" not in t.model.calls[-1]  # el helper de los tests lo deja en 0
    t.cfg.gen_prefill_chunk = 1024
    t.generate_batch([torch.tensor([[1]])], sample=False, max_new_tokens=4)
    assert t.model.calls[-1]["prefill_chunk_size"] == 1024
    assert Config().gen_prefill_chunk == 1024 and Config().gen_batch_tokens == 65536


def test_train_step_generates_the_whole_batch_at_once(monkeypatch):
    from types import SimpleNamespace

    import torch

    import rag_sdft_01.trainer as tr
    from rag_sdft_01.config import Config

    t = SDFTTrainer.__new__(SDFTTrainer)
    t.cfg = Config(queries_per_batch=3, max_new_tokens=8, max_model_len=64)
    from pathlib import Path

    t.device, t.step, t.skipped, t.run_dir = "cpu", 0, Counter(), Path("no-se-escribe")
    t.checkpointing = True
    w = torch.nn.Parameter(torch.ones(1))
    t.a = SimpleNamespace(fingerprint=lambda: 0, trainable_parameters=lambda: [w], ema_update=lambda d: None,
                          b_norms=lambda: {})
    t.optimizer = SimpleNamespace(step=lambda: None, zero_grad=lambda **k: None)
    t.scheduler = SimpleNamespace(step=lambda: None, get_last_lr=lambda: [1e-4])
    t.next_batch = lambda: [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    t._ids = lambda msgs: torch.tensor([[1, 2]])
    monkeypatch.setattr(tr, "student_messages", lambda ex: ex)
    monkeypatch.setattr(tr.glog, "append_gz", lambda path, rec: None)
    batches = []

    def gen_batch(prompts, *, sample, max_new_tokens):
        batches.append((len(prompts), sample))
        return [torch.tensor([5, 2]), torch.tensor([], dtype=torch.long), torch.tensor([6, 6])]

    graded = []

    def grade(ex, prompt_ids, gen_ids, *, kind, with_grad):
        graded.append((ex["id"], gen_ids.tolist()))
        rec = {"exercise_id": ex["id"], "n_tokens": len(gen_ids), "kl_mean": 0.1, "rkl_mean": 0.2, "loss_parts": {},
               "kl_by_segment": {}, "rkl_by_segment": {}, "tokens_by_segment": {}, "loss_parts_by_segment": {},
               "truncated": gen_ids.tolist()[-1] != 2}
        return (w * 0.5).sum(), rec

    t.generate_batch, t.grade = gen_batch, grade
    m = t.train_step()
    assert batches == [(3, True)]  # los tres ejercicios en una sola generación, con sampling
    assert graded == [("a", [5, 2]), ("c", [6, 6])]  # la vacía no se puntúa
    assert m["valid"] == 2 and m["skipped_total"] == {"empty_generation": 1}
    assert m["gen_tokens_mean"] == 1.3 and m["truncated"] == 1  # promedio de todo lo generado (lo que cuesta tiempo)
    assert m["gen_seconds"] >= 0 and m["grade_seconds"] >= 0


def _oom_trainer(checkpointing, device="cuda"):
    t = SDFTTrainer.__new__(SDFTTrainer)
    t.checkpointing, t.device, calls = checkpointing, device, []
    t.enable_checkpointing = lambda: (calls.append("ckpt"), setattr(t, "checkpointing", True))

    def grade(ex, prompt_ids, gen_ids, *, kind, with_grad):
        import torch

        calls.append(("grade", t.checkpointing))
        if not t.checkpointing:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "loss", "record"

    t.grade = grade
    return t, calls


def test_out_of_memory_without_checkpointing_turns_it_on_and_retries(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    t, calls = _oom_trainer(checkpointing=False)
    assert t.grade_train({"id": "x"}, torch.ones(1, 3), torch.ones(2)) == ("loss", "record")
    assert calls == [("grade", False), "ckpt", ("grade", True)]
    assert t.checkpointing  # queda prendido para el resto de la corrida


def test_out_of_memory_with_checkpointing_already_on_is_raised():
    import pytest
    import torch

    t, _ = _oom_trainer(checkpointing=True)
    t.grade = lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory"))
    with pytest.raises(torch.OutOfMemoryError):
        t.grade_train({"id": "x"}, torch.ones(1, 3), torch.ones(2))


def test_logits_only_asks_for_the_generated_positions():
    from types import SimpleNamespace

    import torch

    seen = {}

    def model(input_ids, attention_mask, use_cache, logits_to_keep):
        seen["keep"], seen["len"] = logits_to_keep, input_ids.shape[1]
        pos = torch.arange(input_ids.shape[1] - logits_to_keep, input_ids.shape[1], dtype=torch.float)
        return SimpleNamespace(logits=pos.view(1, -1, 1))  # el "logit" es la posición que lo predice

    t = SDFTTrainer.__new__(SDFTTrainer)
    t.model = model
    out = t._logits(torch.tensor([[1, 1, 1, 1]]), torch.tensor([7, 8, 9]))
    assert seen == {"keep": 4, "len": 7}
    assert out.view(-1).tolist() == [3.0, 4.0, 5.0]  # posiciones p-1 .. p+n-2, como antes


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
