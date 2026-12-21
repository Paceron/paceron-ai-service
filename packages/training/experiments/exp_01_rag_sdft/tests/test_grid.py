import json
import sys

import pytest

from rag_sdft_01 import grading_log as glog
from rag_sdft_01.config import EXPERIMENT_DIR, load_config
from rag_sdft_01.grid import (GridSpec, combinations, is_done, label, launch, load_grid, plan,
                              set_aside_incomplete, summarize)
from rag_sdft_01.grid_report import build_grid_report

LIMITS = ["max_new_tokens=64", "max_model_len=512"]


def test_grid_yaml_gives_nine_runs_that_load_with_real_types():
    spec = load_grid(EXPERIMENT_DIR / "grid.yaml")
    items = plan(spec, "g")
    assert len(items) == 9
    assert [it["label"] for it in items][:3] == ["ema0.957-lr1e-05", "ema0.957-lr0.0001", "ema0.957-lr0.0002"]
    for it in items:
        cfg = load_config(EXPERIMENT_DIR / "config.yaml", LIMITS + it["overrides"])
        assert isinstance(cfg.learning_rate, float) and cfg.learning_rate == it["combo"]["learning_rate"]
        assert cfg.ema_decay == it["combo"]["ema_decay"]
        assert cfg.steps == 32 and cfg.run_name == f"g/{it['label']}"


def test_only_first_run_evaluates_step_zero():
    items = plan(GridSpec(grid={"ema_decay": [0.9, 0.99], "learning_rate": [1e-4]}), "g")
    flags = [load_config(None, LIMITS + it["overrides"]).eval_at_start for it in items]
    assert flags == [True, False]


def test_learning_rate_without_dot_is_a_float():
    # PyYAML lee "1e-5" como texto: la config lo tiene que convertir igual.
    assert load_config(None, LIMITS + ["learning_rate=1e-5"]).learning_rate == 1e-5
    with pytest.raises(ValueError):
        load_config(None, LIMITS + ["learning_rate=rapido"])


def test_combinations_and_labels():
    assert combinations({"a": [1, 2], "b": ["x"]}) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]
    assert label({"ema_decay": 0.997, "learning_rate": 2e-4}) == "ema0.997-lr0.0002"


def test_load_grid_rejects_bad_specs(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("grid: {ema_decay: []}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_grid(p)
    p.write_text("common: {steps: 8}\ngrid: {steps: [8, 16]}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_grid(p)


def test_launch_runs_in_parallel_and_reports_failures(tmp_path):
    ok = [sys.executable, "-c", "print('hola')"]
    bad = [sys.executable, "-c", "import sys; sys.exit(3)"]
    finished = []
    res = launch([{"label": "a", "cmd": ok}, {"label": "b", "cmd": bad}, {"label": "c", "cmd": ok}],
                 parallel=2, log_dir=tmp_path, on_finish=finished.append, poll_seconds=0.05)
    assert sorted((r["label"], r["returncode"]) for r in res) == [("a", 0), ("b", 3), ("c", 0)]
    assert len(finished) == 3
    assert (tmp_path / "a.log").read_text(encoding="utf-8").strip() == "hola"


def test_incomplete_run_is_renamed_not_deleted(tmp_path):
    done, cut = tmp_path / "done", tmp_path / "cut"
    (done / "adapter").mkdir(parents=True)
    (cut / "steps.jsonl").parent.mkdir(parents=True)
    (cut / "steps.jsonl").write_text("{}\n", encoding="utf-8")
    assert is_done(done) and set_aside_incomplete(done) is None
    moved = set_aside_incomplete(cut)
    assert moved is not None and not cut.exists() and (moved / "steps.jsonl").exists()


def _fake_run(grid_dir, lab, ema, lr, with_base=False):
    d = grid_dir / lab
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"ema_decay": ema, "learning_rate": lr, "steps": 2}), encoding="utf-8")
    if with_base:
        glog.append_jsonl(d / "evals.jsonl", {"step": 0, "exercises": {"kl_mean": 0.5}, "sandbox": {"success": {"ok": 1, "n": 4}}})
    glog.append_jsonl(d / "steps.jsonl", {"step": 1, "kl_mean": 0.3, "seconds": 10, "vram_max_gb": 9.5})
    glog.append_jsonl(d / "evals.jsonl", {"step": 2, "exercises": {"kl_mean": 0.2, "drift_kl": 0.1},
                                           "sandbox": {"success": {"ok": 3, "n": 4}}})
    (d / "adapter").mkdir()


def test_summary_and_report(tmp_path):
    g = tmp_path / "grid-x"
    g.mkdir()
    (g / "grid.json").write_text(json.dumps({"grid": {"ema_decay": [0.9], "learning_rate": [1e-4, 2e-4]}}), encoding="utf-8")
    _fake_run(g, "ema0.9-lr0.0001", 0.9, 1e-4, with_base=True)
    _fake_run(g, "ema0.9-lr0.0002", 0.9, 2e-4)
    s = summarize(g)
    assert s["baseline"]["sb_success"] == 0.25
    assert [r["final"]["sb_success"] for r in s["runs"]] == [0.75, 0.75]
    assert s["runs"][0]["params"] == {"ema_decay": 0.9, "learning_rate": 1e-4}
    html = build_grid_report(g).read_text(encoding="utf-8")
    assert "ema0.9-lr0.0002" in html


def test_launch_staggers_starts(tmp_path):
    import time

    ok = [sys.executable, "-c", "pass"]
    t0 = time.time()
    launch([{"label": "a", "cmd": ok}, {"label": "b", "cmd": ok}], parallel=2, log_dir=tmp_path,
           poll_seconds=0.05, stagger_seconds=0.6)
    assert time.time() - t0 >= 0.6


def test_progress_estimates_and_grid_view(tmp_path):
    from rag_sdft_01.progress import Progress, grid_lines, planned_evals, read, render_line

    assert planned_evals(16, 8, True) == [0, 8, 16]
    assert planned_evals(32, 16, False) == [16, 32]
    run = tmp_path / "g" / "a"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    p = Progress(run, steps=4, eval_every=0, eval_at_start=True, echo=False)
    assert p.eta() is None  # todavía no midió nada
    p.eval_start(0, 2)
    p.eval_tick("ejercicios", 1, 2)
    p.eval_tick("sandbox", 1, 1)
    p.eval_end()
    p.step_done(1, 10.0)
    s = read(run)
    assert s["step"] == 1 and s["evals_done"] == 1 and s["evals_total"] == 2
    assert s["eta_s"] is not None and s["eta_s"] >= 3 * 10.0  # 3 pasos + la evaluación final
    assert 0 <= s["fraction"] < 1 and "paso 1/4" in render_line(s)
    p.finish()
    assert read(run)["fraction"] == 1.0
    (tmp_path / "g" / "grid.json").write_text(json.dumps({"parallel": 2, "runs": [{"label": "a"}, {"label": "b"}]}),
                                              encoding="utf-8")
    lines = grid_lines(tmp_path / "g")
    assert "1 terminadas" in lines[0] and "1 en cola" in lines[0] and any("en cola" in x for x in lines[2:])


def test_stopping_a_grid_cancels_the_running_ones_and_skips_the_rest(tmp_path):
    import time

    slow = [sys.executable, "-c", "import time; time.sleep(30)"]
    t0 = time.time()
    res = launch([{"label": "a", "cmd": slow}, {"label": "b", "cmd": slow}], parallel=1, log_dir=tmp_path,
                 poll_seconds=0.05, should_stop=lambda: time.time() - t0 > 0.5)
    assert time.time() - t0 < 15
    assert [r["label"] for r in res] == ["a"] and res[0]["returncode"] != 0 and res[0]["cancelled"]
    assert not (tmp_path / "b.log").exists()


def test_report_with_three_keys_shows_every_run(tmp_path):
    g = tmp_path / "grid-3"
    g.mkdir()
    grid = {"loss": ["forward", "reverse"], "learning_rate": [1e-4], "ema_decay": [0.9]}
    (g / "grid.json").write_text(json.dumps({"grid": grid}), encoding="utf-8")
    _fake_run(g, "f", 0.9, 1e-4)
    html = build_grid_report(g).read_text(encoding="utf-8")
    assert "primera combinación" not in html
    assert "combos(rest)" in html and 'id="axes"' in html
