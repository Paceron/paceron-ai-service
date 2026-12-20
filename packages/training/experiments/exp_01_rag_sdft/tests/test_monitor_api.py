import gzip
import json
import os
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from rag_sdft_01.config import EXPERIMENT_DIR
from rag_sdft_01.monitor_api import create_app
from rag_sdft_01.progress import Progress

TOKEN = "token-de-prueba"
H = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def env(tmp_path):
    data = yaml.safe_load((EXPERIMENT_DIR / "config.yaml").read_text(encoding="utf-8"))
    data["output_dir"] = str(tmp_path / "out")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    runs = tmp_path / "out" / "runs"
    run = runs / "prueba"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"steps": 4, "ema_decay": 0.99, "learning_rate": 1e-4}), encoding="utf-8")
    (run / "steps.jsonl").write_text(json.dumps({"step": 1, "loss": 0.5, "loss_parts": {"forward": 0.3, "reverse": 0.2}}) + "\n",
                                     encoding="utf-8")
    (run / "evals.jsonl").write_text(json.dumps({"step": 0, "exercises": {"kl_mean": 0.4}}) + "\n", encoding="utf-8")
    (run / "sandbox_step_0000.jsonl").write_text(json.dumps({"id": "c1", "turns": [{"raw_outputs": ["a", "b"]}]}) + "\n",
                                                 encoding="utf-8")
    with gzip.open(run / "gradings_eval.jsonl.gz", "wt", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps({"step": 0, "student_text": f"texto {i}", "positions": [{"tok": "a", "kl": 0.1}]}) + "\n")
    (run / "report.html").write_text("<html>reporte</html>", encoding="utf-8")
    p = Progress(run, steps=4, eval_every=0, eval_at_start=True, echo=False)
    p.step_done(1, 10.0)
    launched = []

    def fake_launcher(cmd, log_path):
        launched.append((cmd, log_path))
        return 4242

    KILLED.clear()
    client = TestClient(create_app(TOKEN, cfg_path, launcher=fake_launcher, killer=KILLED.append))
    return client, runs, launched


KILLED: list[int] = []


def test_token_explorer_is_built_while_the_run_is_going(env):
    client, runs, _ = env
    run = runs / "prueba"
    (run / "report.html").unlink()  # todavía no tocaba rearmarlo (report_every)
    assert client.get("/api/runs/prueba", headers=H).json()["has_report"] is True
    assert "texto 2" in client.get("/api/runs/prueba/report", headers=H).text
    old = time.time() - 60
    os.utime(run / "report.html", (old, old))
    with gzip.open(run / "gradings_train.jsonl.gz", "at", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 1, "student_text": "texto nuevo", "positions": []}) + "\n")
    assert "texto nuevo" in client.get("/api/runs/prueba/report", headers=H).text  # se rearma con lo nuevo


def test_no_token_explorer_without_data(env):
    client, runs, _ = env
    (runs / "vacia").mkdir()
    (runs / "vacia" / "config.json").write_text("{}", encoding="utf-8")
    assert client.get("/api/runs/vacia", headers=H).json()["has_report"] is False
    assert client.get("/api/runs/vacia/report", headers=H).status_code == 404


def test_cancel_signals_the_training_process(env):
    client, _, _ = env
    assert client.post("/api/runs/prueba/cancel").status_code == 401
    r = client.post("/api/runs/prueba/cancel", headers=H)
    assert r.status_code == 200 and KILLED == [os.getpid()]  # el pid que escribió progress.json
    assert client.post("/api/runs/nada/cancel", headers=H).status_code == 404


def test_cancelled_run_keeps_its_files_and_is_not_active(env):
    client, runs, _ = env
    p = Progress(runs / "prueba", steps=4, eval_every=0, eval_at_start=True, echo=False)
    p.step_done(1, 10.0)
    p.cancel()
    st = client.get("/api/runs/prueba", headers=H).json()["status"]
    assert st["phase"] == "cancelada" and st["eta_s"] == 0 and st["step"] == 1
    assert client.post("/api/runs/prueba/cancel", headers=H).status_code == 409
    assert KILLED == []
    assert client.get("/api/playground/status", headers=H).json()["trainings"] == []
    assert client.get("/api/runs/prueba/report", headers=H).status_code == 200


def test_run_whose_process_died_shows_as_interrupted_and_cannot_be_cancelled(env, monkeypatch):
    import rag_sdft_01.progress as prog

    client, _, _ = env
    monkeypatch.setattr(prog, "pid_alive", lambda pid: False)  # kill -9, OOM del sistema, pod reiniciado
    st = client.get("/api/runs/prueba", headers=H).json()["status"]
    assert st["phase"] == "interrumpida" and st["eta_s"] == 0 and st["fraction"] == 0.25
    assert "paso 1/4" in st["detail"]
    assert client.post("/api/runs/prueba/cancel", headers=H).status_code == 409 and KILLED == []
    assert client.get("/api/playground/status", headers=H).json()["trainings"] == []


def test_failed_run_shows_the_error(env):
    client, runs, _ = env
    p = Progress(runs / "prueba", steps=4, eval_every=0, eval_at_start=True, echo=False)
    p.step_done(1, 10.0)
    p.fail("OutOfMemoryError: CUDA out of memory")
    st = client.get("/api/runs/prueba", headers=H).json()["status"]
    assert st["phase"] == "falló" and st["eta_s"] == 0 and st["fraction"] == 0.25
    assert st["detail"] == "falló en el paso 1/4: OutOfMemoryError: CUDA out of memory"
    assert client.post("/api/runs/prueba/cancel", headers=H).status_code == 409


def test_health_is_open_but_the_rest_needs_the_token(env):
    client, _, _ = env
    assert client.get("/api/health").json() == {"ok": True}
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", headers={"Authorization": "Bearer otro"}).status_code == 401
    assert client.get("/api/runs", headers=H).status_code == 200


def test_lists_runs_and_grids_with_progress(env):
    client, runs, _ = env
    g = runs / "grid-a"
    (g / "ema0.9").mkdir(parents=True)
    (g / "ema0.9" / "config.json").write_text("{}", encoding="utf-8")
    (g / "grid.json").write_text(json.dumps({"parallel": 2, "grid": {"ema_decay": [0.9, 0.99]},
                                             "runs": [{"label": "ema0.9"}, {"label": "ema0.99"}]}), encoding="utf-8")
    items = {x["name"]: x for x in client.get("/api/runs", headers=H).json()}
    assert items["prueba"]["status"]["step"] == 1 and items["prueba"]["config"]["ema_decay"] == 0.99
    assert [r["name"] for r in items["grid-a"]["runs"]] == ["grid-a/ema0.9", "grid-a/ema0.99"]
    assert items["grid-a"]["runs"][1]["queued"] is True
    assert client.get("/api/runs/grid-a/ema0.9", headers=H).status_code == 200


def test_run_detail_has_steps_with_loss_parts(env):
    client, _, _ = env
    d = client.get("/api/runs/prueba", headers=H).json()
    assert d["steps"][0]["loss_parts"] == {"forward": 0.3, "reverse": 0.2}
    assert d["evals"][0]["exercises"]["kl_mean"] == 0.4


def test_rejects_path_tricks(env):
    client, _, _ = env
    for bad in ("../secreto", "a/b/c", "..", "%2e%2e"):
        assert client.get(f"/api/runs/{bad}", headers=H).status_code in (400, 404)


def test_download_is_one_json_with_everything(env):
    client, _, _ = env
    r = client.get("/api/runs/prueba/download", headers=H)
    assert r.status_code == 200 and "prueba.json" in r.headers["content-disposition"]
    data = r.json()
    assert data["metadata"]["run"] == "prueba" and "fields" in data["metadata"]
    assert [g["student_text"] for g in data["gradings_eval"]] == ["texto 0", "texto 1", "texto 2"]
    assert data["gradings_train"] == []
    assert data["sandbox"]["0"][0]["id"] == "c1"
    assert data["counts"] == {"gradings_train": 0, "gradings_eval": 3, "sandbox_outputs": 2, "steps": 1, "evals": 1}


def test_report_is_served(env):
    client, _, _ = env
    assert "reporte" in client.get("/api/runs/prueba/report", headers=H).text


def test_launch_run_validates_and_calls_step_03(env):
    client, _, launched = env
    r = client.post("/api/runs", headers=H, json={"run_name": "nueva", "overrides": {
        "steps": 16, "lora_r": 16, "ema_decay": 0.99, "learning_rate": 1e-4}})
    assert r.status_code == 200, r.text
    cmd, log = launched[0]
    assert cmd[1].endswith("step_03_train.py")
    assert "learning_rate=0.0001" in cmd and "run_name=nueva" in cmd and log.name == "nueva.log"


@pytest.mark.parametrize("body,code", [
    ({"run_name": "prueba", "overrides": {}}, 409),                    # ya existe
    ({"run_name": "../x", "overrides": {}}, 400),                      # nombre raro
    ({"run_name": "n1", "overrides": {"output_dir": "/tmp"}}, 400),    # clave bloqueada
    ({"run_name": "n2", "overrides": {"no_existe": 1}}, 400),          # clave desconocida
    ({"run_name": "n3", "overrides": {"loss": "otra"}}, 400),          # valor inválido
    ({"run_name": "n4", "overrides": {"steps": "muchos"}}, 400),       # tipo inválido
])
def test_launch_run_rejects_bad_requests(env, body, code):
    client, _, launched = env
    assert client.post("/api/runs", headers=H, json=body).status_code == code
    assert launched == []


def test_launch_grid_writes_spec_and_calls_step_05(env):
    client, runs, launched = env
    r = client.post("/api/grids", headers=H, json={"name": "g1", "parallel": 2, "common": {"steps": 16},
                                                   "grid": {"ema_decay": [0.9, 0.99], "learning_rate": [1e-4]}})
    assert r.status_code == 200, r.text
    assert r.json()["runs"] == ["ema0.9-lr0.0001", "ema0.99-lr0.0001"]
    cmd, _ = launched[0]
    assert cmd[1].endswith("step_05_grid.py") and (runs.parent / "grids" / "g1.yaml").exists()
    bad = client.post("/api/grids", headers=H, json={"name": "g2", "grid": {"ema_decay": []}})
    assert bad.status_code == 400 and not (runs.parent / "grids" / "g2.yaml").exists()


def test_config_lists_defaults_and_locked_keys(env):
    client, _, _ = env
    c = client.get("/api/config", headers=H).json()
    assert "output_dir" in c["locked"] and "learning_rate" in c["editable"] and c["defaults"]["loss"] == "mixed"
