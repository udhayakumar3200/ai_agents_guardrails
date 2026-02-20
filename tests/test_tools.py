import pytest

from guardrail_kit import Guardrail, GuardrailBlocked, GuardrailPipeline
from guardrail_kit.tools import guard_tool


async def judge_pass(prompt: str) -> str:
    return "ACTION: PASS\nREASON: OK"


async def judge_fail(prompt: str) -> str:
    return "ACTION: FAIL\nREASON: Blocked"


def _make_pipeline(judge) -> GuardrailPipeline:
    return GuardrailPipeline(
        guardrails=[Guardrail(name="tool-check", policy="tool-policy", on="tool")],
        judge=judge,
    )


async def get_weather(city: str, units: str = "celsius") -> str:
    return f"Weather in {city} ({units})"


async def delete_records(table: str, *, confirm: bool = False) -> str:
    return f"Deleted from {table}"


class TestGuardToolPassThrough:
    async def test_calls_original_and_returns_result(self) -> None:
        pipeline = _make_pipeline(judge_pass)
        guarded = guard_tool(get_weather, pipeline)

        result = await guarded("NYC")
        assert result == "Weather in NYC (celsius)"

    async def test_passes_kwargs(self) -> None:
        pipeline = _make_pipeline(judge_pass)
        guarded = guard_tool(get_weather, pipeline)

        result = await guarded(city="London", units="fahrenheit")
        assert result == "Weather in London (fahrenheit)"


class TestGuardToolBlocking:
    async def test_raises_when_blocked(self) -> None:
        pipeline = _make_pipeline(judge_fail)
        guarded = guard_tool(delete_records, pipeline)

        with pytest.raises(GuardrailBlocked):
            await guarded("users", confirm=True)

    async def test_original_not_called_when_blocked(self) -> None:
        called = False

        async def spy(x: str) -> str:
            nonlocal called
            called = True
            return x

        pipeline = _make_pipeline(judge_fail)
        guarded = guard_tool(spy, pipeline)

        with pytest.raises(GuardrailBlocked):
            await guarded("test")

        assert called is False


class TestArgumentBinding:
    async def test_positional_args_captured(self) -> None:
        captured: bool = False

        async def _judge(prompt: str) -> str:
            nonlocal captured
            if "get_weather" in prompt and "NYC" in prompt:
                captured = True
            return "ACTION: PASS\nREASON: OK"

        pipeline = _make_pipeline(_judge)
        guarded = guard_tool(get_weather, pipeline)
        await guarded("NYC")
        assert captured is True

    async def test_defaults_included(self) -> None:
        async def _judge(prompt: str) -> str:
            if "celsius" in prompt:
                return "ACTION: PASS\nREASON: OK"
            return "ACTION: FAIL\nREASON: Missing default"

        pipeline = _make_pipeline(_judge)
        guarded = guard_tool(get_weather, pipeline)
        result = await guarded("NYC")
        assert result == "Weather in NYC (celsius)"


class TestNamePreservation:
    def test_preserves_function_name(self) -> None:
        pipeline = _make_pipeline(judge_pass)
        guarded = guard_tool(get_weather, pipeline)
        assert guarded.__name__ == "get_weather"

    def test_preserves_docstring(self) -> None:
        async def documented_tool(x: str) -> str:
            """This tool does things."""
            return x

        pipeline = _make_pipeline(judge_pass)
        guarded = guard_tool(documented_tool, pipeline)
        assert guarded.__doc__ == "This tool does things."

    def test_custom_name_override(self) -> None:
        async def _judge(prompt: str) -> str:
            if "my_custom_tool" in prompt:
                return "ACTION: PASS\nREASON: OK"
            return "ACTION: FAIL\nREASON: Wrong name"

        pipeline = _make_pipeline(_judge)
        guarded = guard_tool(get_weather, pipeline, name="my_custom_tool")
        assert guarded.__name__ == "get_weather"
