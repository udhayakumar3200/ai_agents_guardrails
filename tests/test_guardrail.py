import pytest

from guardrail_kit import Guardrail, GuardrailAction, ToolCall


async def mock_judge_fail(prompt: str) -> str:
    return "ACTION: FAIL\nREASON: Contains blocked content"


async def mock_judge_pass(prompt: str) -> str:
    return "ACTION: PASS\nREASON: Content is acceptable"


async def mock_judge_warn(prompt: str) -> str:
    return "ACTION: WARN\nREASON: Borderline content detected"


@pytest.fixture
def input_guardrail() -> Guardrail:
    return Guardrail(name="test-input", policy="Block bad content", on="input")


@pytest.fixture
def tool_guardrail() -> Guardrail:
    return Guardrail(name="test-tool", policy="Block dangerous tools", on="tool")


class TestGuardrailCheck:
    async def test_check_pass(self, input_guardrail: Guardrail) -> None:
        result = await input_guardrail.check("hello world", mock_judge_pass)
        assert result.action is GuardrailAction.PASS
        assert result.passed is True
        assert result.blocked is False
        assert result.guardrail_name == "test-input"

    async def test_check_fail(self, input_guardrail: Guardrail) -> None:
        result = await input_guardrail.check("bad content", mock_judge_fail)
        assert result.action is GuardrailAction.FAIL
        assert result.passed is False
        assert result.blocked is True
        assert "blocked content" in result.reason.lower()

    async def test_check_warn(self, input_guardrail: Guardrail) -> None:
        result = await input_guardrail.check("borderline", mock_judge_warn)
        assert result.action is GuardrailAction.WARN
        assert result.passed is True
        assert result.blocked is False

    async def test_check_tool_call(self, tool_guardrail: Guardrail) -> None:
        tool = ToolCall(name="delete_user", arguments={"user_id": "123"})
        result = await tool_guardrail.check(tool, mock_judge_pass)
        assert result.passed is True

    async def test_defaults_to_fail_on_unparseable(self, input_guardrail: Guardrail) -> None:
        async def bad_judge(prompt: str) -> str:
            return "I don't know what to say"

        result = await input_guardrail.check("test", bad_judge)
        assert result.action is GuardrailAction.FAIL


class TestWithParams:
    def test_with_params_fills_template(self) -> None:
        guardrail = Guardrail(
            name="off-topic",
            policy="Block if not about {topic}",
            on="input",
        )
        filled = guardrail.with_params(topic="cooking")
        assert "cooking" in filled.policy
        assert "{topic}" not in filled.policy

    def test_with_params_preserves_name_and_on(self) -> None:
        guardrail = Guardrail(name="test", policy="{x}", on="output")
        filled = guardrail.with_params(x="value")
        assert filled.name == "test"
        assert filled.on == "output"


class TestBuildJudgePrompt:
    def test_string_content(self, input_guardrail: Guardrail) -> None:
        prompt = input_guardrail._build_judge_prompt("hello")
        assert "Content to evaluate:" in prompt
        assert "hello" in prompt
        assert "Block bad content" in prompt

    def test_tool_call_content(self, tool_guardrail: Guardrail) -> None:
        tool = ToolCall(name="send_email", arguments={"to": "a@b.com"})
        prompt = tool_guardrail._build_judge_prompt(tool)
        assert "Tool call to evaluate:" in prompt
        assert "send_email" in prompt


class TestParseResponse:
    def test_parse_pass(self, input_guardrail: Guardrail) -> None:
        result = input_guardrail._parse_response("ACTION: PASS\nREASON: All good")
        assert result.action is GuardrailAction.PASS
        assert result.reason == "All good"

    def test_parse_fail(self, input_guardrail: Guardrail) -> None:
        result = input_guardrail._parse_response("ACTION: FAIL\nREASON: Bad")
        assert result.action is GuardrailAction.FAIL

    def test_parse_case_insensitive(self, input_guardrail: Guardrail) -> None:
        result = input_guardrail._parse_response("action: pass\nreason: ok")
        assert result.action is GuardrailAction.PASS

    def test_parse_garbage_defaults_to_fail(self, input_guardrail: Guardrail) -> None:
        result = input_guardrail._parse_response("random gibberish")
        assert result.action is GuardrailAction.FAIL
