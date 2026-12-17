from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from paceron_common.settings import Settings
from paceron_harness.api import create_app
from paceron_harness.cli import main
from paceron_harness.rag.agent import RagResult
from paceron_harness.store import SessionStore

FIXTURE = Path(__file__).parent / "fixtures" / "corpus_mini"


def fake_app(tmp_path, status="answered"):
    def agent(user, history, text, now):
        return RagResult(status, f"{status}: {text} ({', '.join(user.roles)})", [{"role": "user", "content": text}])

    settings = Settings.from_env({"AI_SERVICE_TOKEN": "tok"})
    return create_app(settings, {"rag": agent}, SessionStore(tmp_path / "s.db"), clock=lambda: datetime.now(UTC))


def test_try_against_fake_app(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "tok")
    http = TestClient(fake_app(tmp_path))
    code = main(["try", "--url", "http://test", "--question", "hola", "--roles", "runner,trainer"], http=http)
    out = capsys.readouterr().out
    assert code == 0
    assert "answered" in out and "hola (runner, trainer)" in out


def test_try_fails_when_not_answered(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "tok")
    http = TestClient(fake_app(tmp_path, status="refused"))
    assert main(["try", "--url", "http://test"], http=http) == 1


def test_try_reports_http_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "otro")
    http = TestClient(fake_app(tmp_path))
    assert main(["try", "--url", "http://test"], http=http) == 1
    assert "unauthorized" in capsys.readouterr().out


def test_corpus_validate_fixture_ok(capsys):
    assert main(["corpus", "validate", "--dir", str(FIXTURE)]) == 0
    assert "OK" in capsys.readouterr().out


def test_corpus_validate_detects_error(tmp_path, capsys):
    (tmp_path / "00.md").write_text('<section id="s" area="x" title="T" role="runner" source="a">hola</section>', encoding="utf-8")
    assert main(["corpus", "validate", "--dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "<paceron>" in out and "x" in out


def test_corpus_coverage_lists_missing(tmp_path, capsys):
    front = tmp_path / "front"
    for route in ["app/payments/fee.jsx", "app/(tabs)/teams.jsx", "app/otra.jsx", "app/_layout.jsx", "app/teams/_layout.jsx"]:
        (front / route).parent.mkdir(parents=True, exist_ok=True)
        (front / route).write_text("", encoding="utf-8")
    assert main(["corpus", "coverage", "--dir", str(FIXTURE), "--front", str(front)]) == 1
    out = capsys.readouterr().out
    assert "app/otra.jsx" in out
    assert "fee.jsx" not in out and "_layout" not in out


def test_corpus_coverage_ignores_non_screens(tmp_path, capsys):
    # +html, +not-found y los testbeds de desarrollo no son pantallas que vea un usuario.
    front = tmp_path / "front"
    for route in ["app/+html.jsx", "app/+not-found.jsx", "app/(tabs)/profile/payments-testbed.jsx", "app/otra.jsx"]:
        (front / route).parent.mkdir(parents=True, exist_ok=True)
        (front / route).write_text("", encoding="utf-8")
    assert main(["corpus", "coverage", "--dir", str(FIXTURE), "--front", str(front)]) == 1
    out = capsys.readouterr().out
    assert "app/otra.jsx" in out
    assert "+html" not in out and "+not-found" not in out and "testbed" not in out
    assert "1 de 1 pantallas" in out
