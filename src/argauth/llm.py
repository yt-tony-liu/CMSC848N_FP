"""Build the LLM pipeline element for an OpenAI-compatible (vLLM) endpoint."""

import openai
from agentdojo.agent_pipeline import BasePipelineElement, LocalLLM, OpenAILLM

from argauth.config import ModelConfig


def build_llm(model: ModelConfig) -> BasePipelineElement:
    """``native`` uses vLLM's tool-call parser; ``prompting`` uses AgentDojo's text-format tool calls."""
    client = openai.OpenAI(base_url=model.base_url, api_key=model.api_key)
    if model.tool_call_mode == "prompting":
        return LocalLLM(client, model.model_id, temperature=model.temperature)
    return OpenAILLM(client, model.model_id, temperature=model.temperature)


def pipeline_name_prefix(model: ModelConfig) -> str:
    """AgentDojo attacks look up the pipeline name in ``MODEL_NAMES``; these keys map to "Local model"."""
    return "local" if model.tool_call_mode == "prompting" else "vllm_parsed"
