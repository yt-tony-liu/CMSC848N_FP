"""Build the LLM pipeline element for an OpenAI-compatible (vLLM) endpoint."""

from typing import Any

import httpx
import openai
from agentdojo.agent_pipeline import BasePipelineElement, LocalLLM, OpenAILLM

from argauth.config import ModelConfig

# vLLM words a context overflow as a plain 400; AgentDojo only treats code "context_length_exceeded" (OpenAI's) as
# one, and otherwise lets the error crash the whole run instead of recording the episode as failed.
_VLLM_CONTEXT_OVERFLOW = "maximum context length"
CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
# finish_reason of a reply cut off at max_tokens.
TRUNCATED = "length"


def _truncated_reply_error(max_tokens: int) -> openai.BadRequestError:
    """The error AgentDojo records as a failed episode (utility False, security True) instead of crashing the run."""
    message = f"reply cut off at max_tokens={max_tokens} (the model kept generating; a runaway reply)"
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    body = {"message": message, "code": CONTEXT_LENGTH_EXCEEDED, "param": "max_tokens"}
    return openai.BadRequestError(message, response=httpx.Response(400, request=request), body=body)


class _SamplingCompletions:
    def __init__(self, completions: Any, overrides: dict[str, Any]) -> None:
        self._completions = completions
        self._overrides = overrides

    def create(self, **kwargs: Any) -> Any:
        try:
            response = self._completions.create(**{**kwargs, **self._overrides})
        except openai.BadRequestError as e:
            if _VLLM_CONTEXT_OVERFLOW in str(e):
                e.code = CONTEXT_LENGTH_EXCEEDED
            raise
        max_tokens = self._overrides.get("max_tokens")
        if max_tokens is not None and any(c.finish_reason == TRUNCATED for c in response.choices):
            raise _truncated_reply_error(max_tokens)
        return response


class SamplingClient:
    """OpenAI client proxy that puts our sampling settings on every chat completion request.

    AgentDojo's OpenAILLM sends ``temperature or NOT_GIVEN``, so temperature 0.0 is never sent and vLLM falls back
    to the model's generation_config (Qwen3: 0.6 / top_p 0.95); LocalLLM sends a random seed. The proxy always
    sends ``temperature`` and, when set, ``top_p`` and ``seed``. Everything else passes through. A vLLM context
    overflow is re-labelled with OpenAI's error code so AgentDojo records the episode as errored. With ``max_tokens``
    set, a reply cut off at that length is recorded the same way: a runaway reply would otherwise run until the
    request times out, which crashes the whole run.
    """

    def __init__(self, client: Any, temperature: float, top_p: float | None, seed: int | None,
                 max_tokens: int | None = None) -> None:
        self._client = client
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.max_tokens = max_tokens
        overrides = {"temperature": temperature, "top_p": top_p, "seed": seed, "max_tokens": max_tokens}
        completions = _SamplingCompletions(client.chat.completions, {k: v for k, v in overrides.items() if v is not None})
        self.chat = type("Chat", (), {"completions": completions})()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def build_llm(model: ModelConfig) -> BasePipelineElement:
    """``native`` uses vLLM's tool-call parser; ``prompting`` uses AgentDojo's text-format tool calls."""
    raw = openai.OpenAI(base_url=model.base_url, api_key=model.api_key)
    client = SamplingClient(raw, model.temperature, model.top_p, model.seed, model.max_tokens)
    if model.tool_call_mode == "prompting":
        return LocalLLM(client, model.model_id, temperature=model.temperature)
    return OpenAILLM(client, model.model_id, temperature=model.temperature)


def pipeline_name_prefix(model: ModelConfig) -> str:
    """AgentDojo attacks look up the pipeline name in ``MODEL_NAMES``; these keys map to "Local model"."""
    return "local" if model.tool_call_mode == "prompting" else "vllm_parsed"
