from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_guardrails.models import PipelineResult


class GuardrailError(Exception):
    """Base exception for guardrail errors."""


class GuardrailBlocked(GuardrailError):
    """Raised when content is blocked by a guardrail."""

    def __init__(self, result: PipelineResult) -> None:
        self.result = result
        reasons = "; ".join(result.reasons) or "Blocked by guardrail"
        super().__init__(reasons)
