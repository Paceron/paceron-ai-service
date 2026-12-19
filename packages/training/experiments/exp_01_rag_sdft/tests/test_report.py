import json

from rag_sdft_01 import grading_log as glog
from rag_sdft_01.report import _sample, build_report


def test_sample_keeps_ends_and_size():
    assert _sample(list(range(10)), 0) == list(range(10))
    assert _sample(list(range(100)), 5) == [0, 25, 50, 74, 99]


def test_report_embeds_data_safely(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"steps": 2, "report_max_train_records": 1}), encoding="utf-8")
    glog.append_jsonl(tmp_path / "steps.jsonl", {"step": 1, "kl_mean": 0.3, "kl_by_segment": {"thinking": 0.2}})
    glog.append_jsonl(tmp_path / "evals.jsonl", {"step": 0, "exercises": {"kl_mean": 0.5}, "sandbox": {}})
    rec = {"kind": "train", "step": 1, "exercise_id": "e", "student_text": "</script><b>x</b>", "demo_text": "d",
           "n_tokens": 1, "kl_mean": 0.3, "positions": [{"tok": "</script>", "kl": 0.3, "top_s": [], "top_t": []}]}
    glog.append_gz(tmp_path / "gradings_train.jsonl.gz", rec)
    glog.append_gz(tmp_path / "gradings_train.jsonl.gz", {**rec, "step": 2})
    html = build_report(tmp_path).read_text(encoding="utf-8")
    payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["records"][0]["student_text"] == "</script><b>x</b>"  # el texto no corta el <script>
    assert len(data["records"]) == 1  # report_max_train_records
