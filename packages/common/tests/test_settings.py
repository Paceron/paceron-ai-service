import pytest

from paceron_common.settings import Settings, SettingsError


def test_missing_service_token_fails():
    with pytest.raises(SettingsError):
        Settings.from_env({})


def test_admin_falls_back_to_service():
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc"})
    assert s.service_token == "abc"
    assert s.admin_token == "abc"


def test_model_by_harness():
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc", "PACERON_MODEL_RAG": "openrouter:x/y"})
    assert s.models_by_harness == {"rag": "openrouter:x/y"}


def test_adapters_list():
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc", "PACERON_ADAPTERS": "rag, sql"})
    assert s.adapters == ("rag", "sql")


def test_bad_int_names_variable():
    with pytest.raises(SettingsError, match="PACERON_MAX_MODEL_LEN"):
        Settings.from_env({"AI_SERVICE_TOKEN": "abc", "PACERON_MAX_MODEL_LEN": "abc"})


def test_defaults():
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc"})
    assert s.engine == "openrouter"
    assert s.engine_url == "http://127.0.0.1:8099/v1"
    assert s.max_model_len == 16384
    assert s.max_output_tokens == 1024
    assert s.openrouter_key is None


def test_load_env_file_does_not_override(tmp_path, monkeypatch):
    from paceron_common.settings import load_env_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comentario\nPACERON_X_A=uno\nPACERON_X_B = \"dos\"\n\nPACERON_X_C=nuevo\nexport PACERON_X_D=cuatro\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PACERON_X_C", "viejo")
    for k in ("PACERON_X_A", "PACERON_X_B", "PACERON_X_D"):
        monkeypatch.delenv(k, raising=False)
    load_env_file(env_file)
    import os

    assert os.environ["PACERON_X_A"] == "uno"
    assert os.environ["PACERON_X_B"] == "dos"
    assert os.environ["PACERON_X_C"] == "viejo"
    assert os.environ["PACERON_X_D"] == "cuatro"
    for k in ("PACERON_X_A", "PACERON_X_B", "PACERON_X_D"):
        monkeypatch.delenv(k, raising=False)


def test_load_env_file_missing_is_ok(tmp_path):
    from paceron_common.settings import load_env_file

    load_env_file(tmp_path / "no-existe.env")


def test_debug_ui_flag():
    base = {"AI_SERVICE_TOKEN": "t"}
    assert Settings.from_env(base).debug_ui is False
    for raw in ("1", "true", "TRUE", "yes", "on"):
        assert Settings.from_env({**base, "PACERON_DEBUG_UI": raw}).debug_ui is True
    for raw in ("0", "false", "no", "off", ""):
        assert Settings.from_env({**base, "PACERON_DEBUG_UI": raw}).debug_ui is False
    with pytest.raises(SettingsError, match="PACERON_DEBUG_UI"):
        Settings.from_env({**base, "PACERON_DEBUG_UI": "quizás"})


def test_generation_limits_do_not_need_the_service_token():
    from paceron_common.settings import generation_limits

    assert generation_limits({}) == (16384, 1024)
    assert generation_limits({"PACERON_MAX_MODEL_LEN": "8192", "PACERON_MAX_OUTPUT_TOKENS": "512"}) == (8192, 512)


def test_guardrails_on_unless_turned_off():
    base = {"AI_SERVICE_TOKEN": "t"}
    assert Settings.from_env(base).guardrails is True
    assert Settings.from_env({**base, "PACERON_GUARDRAILS": "1"}).guardrails is True
    assert Settings.from_env({**base, "PACERON_GUARDRAILS": "0"}).guardrails is False


@pytest.mark.parametrize(("engine", "device", "timeout"), [("llamacpp", "cpu", 600), ("vllm", "gpu", 120),
                                                            ("openrouter", "gpu", 120)])
def test_device_and_turn_timeout_follow_the_engine(engine, device, timeout):
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc", "PACERON_ENGINE": engine})
    assert s.device == device
    assert s.turn_timeout_s == timeout


def test_turn_timeout_is_not_read_from_the_environment():
    s = Settings.from_env({"AI_SERVICE_TOKEN": "abc", "PACERON_ENGINE": "vllm", "PACERON_TIMEOUT_S": "5"})
    assert s.turn_timeout_s == 120
