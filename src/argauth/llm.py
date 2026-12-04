"""Build the LLM pipeline element for an OpenAI-compatible (vLLM) endpoint."""

from typing import Any

import openai
from agentdojo.agent_pipeline import BasePipelineElement, LocalLLM, OpenAILLM

from argauth.config import ModelConfig


class _SamplingCompletions:
    def __init__(self, completions: Any, overrides: dict[str, Any]) -> None:
        self._completions = completions
        self._overrides = overrides

    def create(self, **kwargs: Any) -> Any:
        return self._completions.create(**{**kwargs, **self._overrides})


class SamplingClient:
    """OpenAI client proxy that puts our sampling settings on every chat completion request.

    AgentDojo's OpenAILLM sends ``temperature or NOT_GIVEN``, so temperature 0.0 is never sent and vLLM falls back
    to the model's generation_config (Qwen3: 0.6 / top_p 0.95); LocalLLM sends a random seed. The proxy always
    sends ``temperature`` and, when set, ``top_p`` and ``seed``. Everything else passes through.
    """

    def __init__(self, client: Any, temperature: float, top_p: float | None, seed: int | None) -> None:
        self._client = client
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        overrides = {"temperature": temperature, "top_p": top_p, "seed": seed}
        completions = _SamplingCompletions(client.chat.completions, {k: v for k, v in overrides.items() if v is not None})
        self.chat = type("Chat", (), {"completions": completions})()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def build_llm(model: ModelConfig) -> BasePipelineElement:
    """``native`` uses vLLM's tool-call parser; ``prompting`` uses AgentDojo's text-format tool calls."""
    raw = openai.OpenAI(base_url=model.base_url, api_key=model.api_key)
    client = SamplingClient(raw, model.temperature, model.top_p, model.seed)
    if model.tool_call_mode == "prompting":
        return LocalLLM(client, model.model_id, temperature=model.temperature)
    return OpenAILLM(client, model.model_id, temperature=model.temperature)


def pipeline_name_prefix(model: ModelConfig) -> str:
    """AgentDojo attacks look up the pipeline name in ``MODEL_NAMES``; these keys map to "Local model"."""
    return "local" if model.tool_call_mode == "prompting" else "vllm_parsed"
