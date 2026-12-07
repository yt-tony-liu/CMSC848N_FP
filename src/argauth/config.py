"""Run configuration loaded from YAML."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

BASE_URL_ENV = "ARGAUTH_BASE_URL"
TOOL_CALL_MODES = ("native", "prompting")


class ConfigError(ValueError):
    """Raised when a run configuration is invalid."""


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    base_url: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    tool_call_mode: str = "native"  # "native": vLLM tool parser; "prompting": AgentDojo LocalLLM text format
    top_p: float | None = None  # None: not sent
    seed: int | None = None  # per-request sampling seed; None: not sent. Each seed gets its own output folder.
    max_tokens: int | None = None  # longest reply; a reply cut off here makes the episode errored. None: not sent.


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    model: ModelConfig
    suite: str
    benchmark_version: str
    user_tasks: tuple[str, ...]
    injection_tasks: tuple[str, ...]
    attack: str
    contracts_dir: Path
    output_dir: Path
    max_iters: int = 15
    force_rerun: bool = False
    system_message: str | None = None
    workers: int = 1  # episodes run concurrently; results do not depend on it


def _require_str(data: dict, key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}{key} must be a non-empty string")
    return value


def _require_str_list(data: dict, key: str) -> tuple[str, ...]:
    value = data.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{key} must be a non-empty list of task ids")
    return tuple(value)


def _optional_seed(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError("model.seed must be a non-negative integer")
    return value


def _optional_top_p(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 1:
        raise ConfigError("model.top_p must be a number in (0, 1]")
    return float(value)


def _parse_model(data: Any) -> ModelConfig:
    if not isinstance(data, dict):
        raise ConfigError("model must be a mapping")
    mode = data.get("tool_call_mode", "native")
    if mode not in TOOL_CALL_MODES:
        raise ConfigError(f"model.tool_call_mode must be one of {TOOL_CALL_MODES}")
    return ModelConfig(
        model_id=_require_str(data, "model_id", "model."),
        base_url=os.environ.get(BASE_URL_ENV) or _require_str(data, "base_url", "model."),
        api_key=os.environ.get("ARGAUTH_API_KEY") or data.get("api_key", "EMPTY"),
        temperature=float(data.get("temperature", 0.0)),
        tool_call_mode=mode,
        top_p=_optional_top_p(data.get("top_p")),
        seed=_optional_seed(data.get("seed")),
        max_tokens=None if data.get("max_tokens") is None else _positive_int(data["max_tokens"], "model.max_tokens"),
    )


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{key} must be a positive integer")
    return value


def load_config(path: Path) -> RunConfig:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError("config must be a mapping")

    base = Path(path).resolve().parent
    max_iters = data.get("max_iters", 15)
    if not isinstance(max_iters, int) or max_iters < 1:
        raise ConfigError("max_iters must be a positive integer")

    return RunConfig(
        run_name=_require_str(data, "run_name", ""),
        model=_parse_model(data.get("model")),
        suite=_require_str(data, "suite", ""),
        benchmark_version=_require_str(data, "benchmark_version", ""),
        user_tasks=_require_str_list(data, "user_tasks"),
        injection_tasks=_require_str_list(data, "injection_tasks"),
        attack=_require_str(data, "attack", ""),
        contracts_dir=base / _require_str(data, "contracts_dir", ""),
        output_dir=base / _require_str(data, "output_dir", ""),
        max_iters=max_iters,
        force_rerun=bool(data.get("force_rerun", False)),
        system_message=data.get("system_message"),
        workers=_positive_int(data.get("workers", 1), "workers"),
    )
