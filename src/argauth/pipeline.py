"""Assemble an AgentDojo pipeline with our guarded tool executor."""

from agentdojo.agent_pipeline import AgentPipeline, BasePipelineElement, InitQuery, SystemMessage, ToolsExecutionLoop
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.types import ChatUserMessage, text_content_block_from_string

from argauth.guarded_executor import GuardedToolsExecutor


class RepeatQuery(BasePipelineElement):
    """Re-appends the user's request after tool results (AgentDojo's repeat_user_prompt defense).

    Same effect as AgentDojo's repeat_user_prompt, which reuses InitQuery and warns on every turn.
    """

    def query(self, query, runtime, env, messages=(), extra_args={}):
        message = ChatUserMessage(role="user", content=[text_content_block_from_string(query)])
        return query, runtime, env, [*messages, message], extra_args


def build_pipeline(
    llm: BasePipelineElement,
    executor: GuardedToolsExecutor,
    name: str,
    max_iters: int,
    system_message: str | None = None,
    repeat_query: bool = False,
) -> AgentPipeline:
    """Same layout as AgentDojo's undefended pipeline, with the executor swapped for ours."""
    loop = [executor, RepeatQuery(), llm] if repeat_query else [executor, llm]
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop(loop, max_iters=max_iters),
        ]
    )
    pipeline.name = name
    return pipeline
