import gzip

import torch

from rag_sdft_01 import grading_log as glog


class FakeText:
    def __call__(self, i):
        return f"t{i}"


def _record():
    stats = {k: torch.tensor([0.5, 1.5]) for k in ("kl", "rkl", "lp_s", "lp_t", "h_s", "h_t")}
    stats["top_s_ids"] = torch.tensor([[1, 2], [3, 4]])
    stats["top_t_ids"] = torch.tensor([[2, 1], [4, 3]])
    stats["top_s_p"] = torch.tensor([[0.6, 0.4], [0.7, 0.3]])
    stats["top_t_p"] = torch.tensor([[0.8, 0.2], [0.9, 0.1]])
    ex = {"id": "eval:a:0", "demo": {"content": "D"}, "meta": {"tool": "respond"}}
    return glog.build_record(kind="train", step=3, exercise=ex, student_text="ab", gen_ids=[1, 3],
                             tokens=["a", "b"], segments=["thinking", "argument"], weights=[1.0, 0.0],
                             stats=stats, text_of=FakeText(), extra={"truncated": False})


def test_record_shape():
    r = _record()
    assert r["step"] == 3 and r["n_tokens"] == 2 and r["demo_tool"] == "respond"
    assert r["kl_mean"] == 1.0 and r["loss"] == 0.5  # el segundo token tiene peso 0
    assert r["kl_by_segment"] == {"argument": 1.5, "thinking": 0.5}
    p = r["positions"][0]
    assert p["top_s"] == [["t1", 0.6], ["t2", 0.4]] and p["top_t"][0] == ["t2", 0.8]
    assert r["truncated"] is False


def test_gz_roundtrip_and_cut_file(tmp_path):
    path = tmp_path / "g.jsonl.gz"
    glog.append_gz(path, _record())
    glog.append_gz(path, {**_record(), "step": 4})
    assert [r["step"] for r in glog.read_gz(path)] == [3, 4]
    # corrida cortada: un miembro gzip incompleto al final no rompe la lectura
    with path.open("ab") as fh:
        fh.write(gzip.compress(b'{"step": 5}\n')[:15])
    assert [r["step"] for r in glog.read_gz(path)][:2] == [3, 4]


def test_record_keeps_loss_parts_and_reverse():
    stats = {k: torch.tensor([0.5, 1.5]) for k in ("kl", "lp_s", "lp_t", "h_s", "h_t")}
    stats["rkl"] = torch.tensor([0.25, 0.75])
    stats["loss"] = 0.5 * (stats["kl"] + stats["rkl"])
    stats["parts"] = {"forward": 0.5 * stats["kl"], "reverse": 0.5 * stats["rkl"]}
    stats["top_s_ids"] = stats["top_t_ids"] = torch.tensor([[1], [2]])
    stats["top_s_p"] = stats["top_t_p"] = torch.tensor([[1.0], [1.0]])
    ex = {"id": "x", "demo": {"content": "D"}}
    r = glog.build_record(kind="eval", step=0, exercise=ex, student_text="ab", gen_ids=[1, 2], tokens=["a", "b"],
                          segments=["thinking", "thinking"], weights=[1.0, 1.0], stats=stats, text_of=FakeText())
    assert r["loss"] == 0.75 and r["rkl_mean"] == 0.5
    assert r["loss_parts"] == {"forward": 0.5, "reverse": 0.25}
    assert abs(sum(r["loss_parts"].values()) - r["loss"]) < 1e-9
    assert r["rkl_by_segment"] == {"thinking": 0.5}
    assert r["loss_parts_by_segment"] == {"forward": {"thinking": 0.5}, "reverse": {"thinking": 0.25}}
    assert r["positions"][1]["loss"] == 1.125
