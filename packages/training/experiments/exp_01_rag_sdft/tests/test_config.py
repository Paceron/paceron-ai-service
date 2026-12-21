import pytest

from rag_sdft_01.config import EXPERIMENT_DIR, REPO_ROOT, load_config


def test_repo_root():
    assert (REPO_ROOT / "corpus" / "rag").is_dir()
    assert (EXPERIMENT_DIR / "config.yaml").exists()


def test_overrides_and_segment_weights():
    cfg = load_config(EXPERIMENT_DIR / "config.yaml", ["steps=3", "segment_weights.thinking=0", "lora_r=8"])
    assert cfg.steps == 3 and cfg.lora_r == 8
    assert cfg.segment_weights["thinking"] == 0 and cfg.segment_weights["argument"] == 1.0


def test_limits_come_from_agent_settings():
    from paceron_common.settings import Settings

    cfg = load_config(None, [])
    s = Settings.from_env()
    assert cfg.max_new_tokens == s.max_output_tokens
    assert cfg.prompt_budget == s.max_model_len - s.max_output_tokens


def test_unknown_keys_fail():
    with pytest.raises(ValueError):
        load_config(None, ["nope=1"])
    with pytest.raises(ValueError):
        load_config(None, ["segment_weights.nope=1"])


def test_loss_options_are_validated():
    import pytest

    from rag_sdft_01.config import load_config

    lim = ["max_new_tokens=8", "max_model_len=64"]
    cfg = load_config(None, lim)
    assert cfg.loss == "mixed" and cfg.loss_mix == 0.5  # KL simétrica por defecto
    for bad in (["loss=otra"], ["loss_mix=1.5"], ["loss=jsd", "loss_mix=0"]):
        with pytest.raises(ValueError):
            load_config(None, lim + bad)


def test_sandbox_guardrails_off_by_default():
    from rag_sdft_01.config import Config

    assert Config().sandbox_guardrails is False
