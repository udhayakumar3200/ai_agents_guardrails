import pytest

from guardrail_kit import Guardrail, GuardrailAction, GuardrailPipeline, ToolCall


async def judge_pass(prompt: str) -> str:
    return "ACTION: PASS\nREASON: OK"


async def judge_fail(prompt: str) -> str:
    return "ACTION: FAIL\nREASON: Blocked"


def make_judge(results: dict[str, str]):
    """Return a judge that fails for specific guardrail policy keywords."""

    async def judge(prompt: str) -> str:
        for keyword, response in results.items():
            if keyword in prompt:
                return response
        return "ACTION: PASS\nREASON: OK"

    return judge


@pytest.fixture
def input_guardrails() -> list[Guardrail]:
    return [
        Guardrail(name="g1", policy="policy-one", on="input"),
        Guardrail(name="g2", policy="policy-two", on="input"),
    ]


@pytest.fixture
def mixed_guardrails() -> list[Guardrail]:
    return [
        Guardrail(name="input-g", policy="input-policy", on="input"),
        Guardrail(name="output-g", policy="output-policy", on="output"),
        Guardrail(name="tool-g", policy="tool-policy", on="tool"),
    ]


class TestCheckInput:
    async def test_all_pass(self, input_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(guardrails=input_guardrails, judge=judge_pass)
        result = await pipeline.check_input("hello")
        assert result.passed is True
        assert len(result.results) == 2

    async def test_one_fails(self, input_guardrails: list[Guardrail]) -> None:
        judge = make_judge({"policy-two": "ACTION: FAIL\nREASON: Bad"})
        pipeline = GuardrailPipeline(guardrails=input_guardrails, judge=judge)
        result = await pipeline.check_input("hello")
        assert result.blocked is True
        assert "Bad" in result.reasons

    async def test_only_runs_input_guardrails(self, mixed_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(guardrails=mixed_guardrails, judge=judge_pass)
        result = await pipeline.check_input("hello")
        assert len(result.results) == 1
        assert result.results[0].guardrail_name == "input-g"


class TestCheckOutput:
    async def test_runs_output_guardrails(self, mixed_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(guardrails=mixed_guardrails, judge=judge_pass)
        result = await pipeline.check_output("hello")
        assert len(result.results) == 1
        assert result.results[0].guardrail_name == "output-g"


class TestCheckTool:
    async def test_runs_tool_guardrails(self, mixed_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(guardrails=mixed_guardrails, judge=judge_pass)
        tool = ToolCall(name="test_tool", arguments={})
        result = await pipeline.check_tool(tool)
        assert len(result.results) == 1
        assert result.results[0].guardrail_name == "tool-g"


class TestFailFast:
    async def test_fail_fast_stops_on_first_failure(self, input_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(
            guardrails=input_guardrails,
            judge=judge_fail,
            fail_fast=True,
        )
        result = await pipeline.check_input("hello")
        assert result.blocked is True
        assert len(result.results) == 1

    async def test_no_fail_fast_runs_all(self, input_guardrails: list[Guardrail]) -> None:
        pipeline = GuardrailPipeline(
            guardrails=input_guardrails,
            judge=judge_fail,
            fail_fast=False,
        )
        result = await pipeline.check_input("hello")
        assert result.blocked is True
        assert len(result.results) == 2
