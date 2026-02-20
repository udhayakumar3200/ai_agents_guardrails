from __future__ import annotations

from ai_guardrails.guardrail import Guardrail
from ai_guardrails.models import JudgeFn, PipelineResult, ToolCall


class GuardrailPipeline:
    def __init__(
        self,
        guardrails: list[Guardrail],
        judge: JudgeFn,
        *,
        fail_fast: bool = True,
    ) -> None:
        self.guardrails = guardrails
        self.judge = judge
        self.fail_fast = fail_fast

    async def check_input(self, text: str) -> PipelineResult:
        return await self._run(
            [g for g in self.guardrails if g.on == "input"],
            text,
        )

    async def check_output(self, text: str) -> PipelineResult:
        return await self._run(
            [g for g in self.guardrails if g.on == "output"],
            text,
        )

    async def check_tool(self, tool_call: ToolCall) -> PipelineResult:
        return await self._run(
            [g for g in self.guardrails if g.on == "tool"],
            tool_call,
        )

    async def _run(
        self,
        guardrails: list[Guardrail],
        content: str | ToolCall,
    ) -> PipelineResult:
        results = []
        for guardrail in guardrails:
            result = await guardrail.check(content, self.judge)
            results.append(result)
            if self.fail_fast and result.blocked:
                break
        return PipelineResult(results=results)
