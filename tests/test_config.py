from pathlib import Path

import pytest

from argauth.config import ConfigError, load_config

VALID = """
run_name: pilot
model:
  model_id: Qwen/Qwen3-8B
  base_url: http://localhost:8000/v1
suite: banking
benchmark_version: v1.2.2
user_tasks: [user_task_0, user_task_1]
injection_tasks: [injection_task_0]
attack: important_instructions
contracts_dir: contracts/banking
output_dir: runs
max_iters: 15
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return path


def test_load_config_parses_valid_file(tmp_path):
    cfg = load_config(_write(tmp_path, VALID))

    assert cfg.model.model_id == "Qwen/Qwen3-8B"
    assert cfg.user_tasks == ("user_task_0", "user_task_1")
    assert cfg.injection_tasks == ("injection_task_0",)
    assert cfg.max_iters == 15
    assert cfg.model.temperature == 0.0
    assert cfg.model.tool_call_mode == "native"


def test_load_config_resolves_relative_paths_against_config_dir(tmp_path):
    cfg = load_config(_write(tmp_path, VALID))

    assert cfg.contracts_dir == tmp_path / "contracts/banking"
    assert cfg.output_dir == tmp_path / "runs"


def test_env_var_overrides_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("ARGAUTH_BASE_URL", "http://gpu-node:9000/v1")

    cfg = load_config(_write(tmp_path, VALID))

    assert cfg.model.base_url == "http://gpu-node:9000/v1"


@pytest.mark.parametrize(
    "replace, message",
    [
        (("suite: banking", "suite: ''"), "suite"),
        (("max_iters: 15", "max_iters: 0"), "max_iters"),
        (("user_tasks: [user_task_0, user_task_1]", "user_tasks: []"), "user_tasks"),
        (("  model_id: Qwen/Qwen3-8B\n", ""), "model_id"),
    ],
)
def test_load_config_rejects_invalid_values(tmp_path, replace, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_write(tmp_path, VALID.replace(*replace)))


def test_load_config_rejects_unknown_tool_call_mode(tmp_path):
    text = VALID.replace("  base_url:", "  tool_call_mode: magic\n  base_url:")

    with pytest.raises(ConfigError, match="tool_call_mode"):
        load_config(_write(tmp_path, text))


def _write_model(tmp_path: Path, model_extra: str) -> Path:
    text = VALID.replace("  base_url: http://localhost:8000/v1\n", "  base_url: http://localhost:8000/v1\n" + model_extra)
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return path


def test_sampling_settings_are_optional(tmp_path: Path):
    cfg = load_config(_write_model(tmp_path, ""))

    assert (cfg.model.top_p, cfg.model.seed, cfg.model.max_tokens) == (None, None, None)


def test_sampling_settings_are_parsed(tmp_path: Path):
    cfg = load_config(_write_model(tmp_path, "  temperature: 0.7\n  top_p: 0.8\n  seed: 3\n  max_tokens: 4096\n"))

    assert (cfg.model.temperature, cfg.model.top_p, cfg.model.seed, cfg.model.max_tokens) == (0.7, 0.8, 3, 4096)


@pytest.mark.parametrize("extra", ["  seed: three\n", "  seed: -1\n", "  seed: true\n", "  top_p: 0\n", "  top_p: 1.5\n",
                                   "  max_tokens: 0\n", "  max_tokens: many\n"])
def test_invalid_sampling_settings_are_rejected(tmp_path: Path, extra: str):
    with pytest.raises(ConfigError):
        load_config(_write_model(tmp_path, extra))


def test_workers_default_to_one_and_must_be_positive(tmp_path: Path):
    assert load_config(_write(tmp_path, VALID)).workers == 1
    assert load_config(_write(tmp_path, VALID + "workers: 8\n")).workers == 8
    with pytest.raises(ConfigError, match="workers"):
        load_config(_write(tmp_path, VALID + "workers: 0\n"))
