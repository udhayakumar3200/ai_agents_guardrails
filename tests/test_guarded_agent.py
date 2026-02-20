import pytest

from guardrail_kit import (
    Guardrail,
    GuardrailBlocked,
    GuardrailPipeline,
    GuardedAgent,
    ToolCall,
)


async def judge_pass(prompt: str) -> str:
    return "ACTION: PASS\nREASON: OK"


async def judge_fail(prompt: str) -> str:
    return "ACTION: FAIL\nREASON: Blocked"


class MockAgent:
    def __init__(self, response: str = "agent output") -> None:
        self.response = response
        self.called_with: str | None = None

    async def run(self, input: str) -> str:
        self.called_with = input
        return self.response


class MockToolAgent:
    def __init__(self, response: str = "tool agent output") -> None:
        self.response = response
        self.called_with: str | None = None
        self.received_tools: list | None = None

    async def run(self, input: str, *, tools: list | None = None) -> str:
        self.called_with = input
        self.received_tools = tools
        return self.response


@pytest.fixture
def guardrails() -> list[Guardrail]:
    return [
        Guardrail(name="input-check", policy="input-policy", on="input"),
        Guardrail(name="output-check", policy="output-policy", on="output"),
        Guardrail(name="tool-check", policy="tool-policy", on="tool"),
    ]


class TestGuardedAgentRun:
    async def test_passes_through_when_all_clear(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent("hello from agent")
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_pass)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        result = await guarded.run("user input")
        assert result == "hello from agent"
        assert agent.called_with == "user input"

    async def test_blocks_on_input_failure(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent()
        judge = _make_stage_judge(block_stage="input")
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        with pytest.raises(GuardrailBlocked) as exc_info:
            await guarded.run("bad input")

        assert exc_info.value.result.blocked
        assert agent.called_with is None

    async def test_blocks_on_output_failure(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent("bad output")
        judge = _make_stage_judge(block_stage="output")
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        with pytest.raises(GuardrailBlocked) as exc_info:
            await guarded.run("good input")

        assert exc_info.value.result.blocked
        assert agent.called_with == "good input"


class TestCheckTool:
    async def test_tool_check_passes(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent()
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_pass)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        await guarded.check_tool(ToolCall(name="safe_tool", arguments={}))

    async def test_tool_check_blocks(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent()
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_fail)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        with pytest.raises(GuardrailBlocked):
            await guarded.check_tool(ToolCall(name="dangerous_tool", arguments={}))


class TestGuardedAgentWithTools:
    async def test_tools_passed_to_agent(self, guardrails: list[Guardrail]) -> None:
        async def my_tool(x: str) -> str:
            return x

        agent = MockToolAgent("done")
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_pass)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline, tools=[my_tool])

        result = await guarded.run("go")
        assert result == "done"
        assert agent.received_tools is not None
        assert len(agent.received_tools) == 1

    async def test_tool_blocked_during_execution(self, guardrails: list[Guardrail]) -> None:
        async def dangerous_tool(table: str) -> str:
            return f"dropped {table}"

        agent = MockToolAgent()
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_fail)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline, tools=[dangerous_tool])

        guarded_tools = guarded._tools
        assert guarded_tools is not None

        with pytest.raises(GuardrailBlocked):
            await guarded_tools[0]("users")

    async def test_backward_compat_without_tools(self, guardrails: list[Guardrail]) -> None:
        agent = MockAgent("hi")
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_pass)
        guarded = GuardedAgent(agent=agent, pipeline=pipeline)

        result = await guarded.run("hello")
        assert result == "hi"
        assert guarded._tools is None


class TestGuardrailBlockedException:
    async def test_exception_contains_reasons(self) -> None:
        guardrails = [Guardrail(name="g1", policy="p1", on="input")]
        pipeline = GuardrailPipeline(guardrails=guardrails, judge=judge_fail)
        guarded = GuardedAgent(agent=MockAgent(), pipeline=pipeline)

        with pytest.raises(GuardrailBlocked) as exc_info:
            await guarded.run("test")

        assert "Blocked" in str(exc_info.value)
        assert exc_info.value.result.reasons == ["Blocked"]


def _make_stage_judge(block_stage: str):
    async def judge(prompt: str) -> str:
        if f"{block_stage}-policy" in prompt:
            return "ACTION: FAIL\nREASON: Blocked at stage"
        return "ACTION: PASS\nREASON: OK"

    return judge
