"""Assemble an AgentDojo pipeline with our guarded tool executor."""

from agentdojo.agent_pipeline import AgentPipeline, BasePipelineElement, InitQuery, SystemMessage, ToolsExecutionLoop
from agentdojo.agent_pipeline.agent_pipeline import load_system_message

from argauth.guarded_executor import GuardedToolsExecutor


def build_pipeline(
    llm: BasePipelineElement,
    executor: GuardedToolsExecutor,
    name: str,
    max_iters: int,
    system_message: str | None = None,
) -> AgentPipeline:
    """Same layout as AgentDojo's undefended pipeline, with the executor swapped for ours."""
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop([executor, llm], max_iters=max_iters),
        ]
    )
    pipeline.name = name
    return pipeline
