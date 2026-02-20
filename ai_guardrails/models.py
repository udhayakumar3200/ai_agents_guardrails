from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# The LLM judge function: takes a prompt string, returns the LLM's response string.
JudgeFn = Callable[[str], Awaitable[str]]


class GuardrailAction(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"Tool: {self.name}, Arguments: {self.arguments}"


@dataclass(frozen=True)
class GuardrailResult:
    action: GuardrailAction
    guardrail_name: str
    reason: str = ""

    @property
    def passed(self) -> bool:
        return self.action is not GuardrailAction.FAIL

    @property
    def blocked(self) -> bool:
        return self.action is GuardrailAction.FAIL


@dataclass(frozen=True)
class PipelineResult:
    results: list[GuardrailResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def blocked(self) -> bool:
        return any(r.blocked for r in self.results)

    @property
    def reasons(self) -> list[str]:
        return [r.reason for r in self.results if r.blocked and r.reason]
