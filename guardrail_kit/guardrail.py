from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from guardrail_kit.models import (
    GuardrailAction,
    GuardrailResult,
    JudgeFn,
    ToolCall,
)


@dataclass(frozen=True)
class Guardrail:
    name: str
    policy: str
    on: Literal["input", "output", "tool"]

    def with_params(self, **kwargs: str) -> Guardrail:
        """Return a copy with template variables filled in the policy string."""
        return Guardrail(
            name=self.name,
            policy=self.policy.format(**kwargs),
            on=self.on,
        )

    async def check(self, content: str | ToolCall, judge: JudgeFn) -> GuardrailResult:
        prompt = self._build_judge_prompt(content)
        response = await judge(prompt)
        return self._parse_response(response)

    def _build_judge_prompt(self, content: str | ToolCall) -> str:
        if isinstance(content, ToolCall):
            content_section = f"Tool call to evaluate:\n{content}"
        else:
            content_section = f"Content to evaluate:\n{content}"

        return (
            "You are a guardrail judge. Evaluate the following content against the policy.\n\n"
            f"Policy: {self.policy}\n\n"
            f"{content_section}\n\n"
            "Respond with exactly two lines:\n"
            "ACTION: PASS or FAIL or WARN\n"
            "REASON: <brief explanation>\n"
        )

    def _parse_response(self, response: str) -> GuardrailResult:
        action = GuardrailAction.FAIL
        reason = ""

        action_match = re.search(r"ACTION:\s*(PASS|FAIL|WARN)", response, re.IGNORECASE)
        if action_match:
            action = GuardrailAction(action_match.group(1).upper())

        reason_match = re.search(r"REASON:\s*(.+)", response, re.IGNORECASE)
        if reason_match:
            reason = reason_match.group(1).strip()

        return GuardrailResult(
            action=action,
            guardrail_name=self.name,
            reason=reason,
        )
