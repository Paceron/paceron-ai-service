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
