from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any, Protocol

from ai_guardrails.exceptions import GuardrailBlocked
from ai_guardrails.models import ToolCall
from ai_guardrails.pipeline import GuardrailPipeline
from ai_guardrails.tools import guard_tool


class Agent(Protocol):
    async def run(self, input: str) -> str: ...


class ToolAgent(Protocol):
    async def run(
        self,
        input: str,
        *,
        tools: list[Callable[..., Coroutine[Any, Any, Any]]],
    ) -> str: ...


class GuardedAgent:
    def __init__(
        self,
        agent: Agent | ToolAgent,
        pipeline: GuardrailPipeline,
        *,
        tools: list[Callable[..., Coroutine[Any, Any, Any]]] | None = None,
    ) -> None:
        self.agent = agent
        self.pipeline = pipeline
        self._tools: list[Callable[..., Coroutine[Any, Any, Any]]] | None = None
        if tools is not None:
            self._tools = [guard_tool(t, pipeline) for t in tools]

    async def run(self, input: str) -> str:
        input_result = await self.pipeline.check_input(input)
        if input_result.blocked:
            raise GuardrailBlocked(input_result)

        if self._tools is not None:
            output = await self.agent.run(input, tools=self._tools)  # type: ignore[call-arg]
        else:
            output = await self.agent.run(input)

        output_result = await self.pipeline.check_output(output)
        if output_result.blocked:
            raise GuardrailBlocked(output_result)

        return output

    async def check_tool(self, tool_call: ToolCall) -> None:
        """Utility for agents to call before executing a tool."""
        result = await self.pipeline.check_tool(tool_call)
        if result.blocked:
            raise GuardrailBlocked(result)
