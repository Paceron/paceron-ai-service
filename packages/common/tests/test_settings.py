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
