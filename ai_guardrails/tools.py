from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Coroutine
from typing import Any

from ai_guardrails.exceptions import GuardrailBlocked
from ai_guardrails.models import ToolCall
from ai_guardrails.pipeline import GuardrailPipeline


def guard_tool(
    fn: Callable[..., Coroutine[Any, Any, Any]],
    pipeline: GuardrailPipeline,
    *,
    name: str | None = None,
) -> Callable[..., Coroutine[Any, Any, Any]]:
    """Wrap an async tool function so every call is checked by the pipeline.

    Before each invocation, builds a ``ToolCall`` from the function name and
    bound arguments, runs ``pipeline.check_tool()``, and raises
    ``GuardrailBlocked`` if the call is blocked.  Otherwise calls through to
    the original function.

    Parameters
    ----------
    fn:
        The async tool function to wrap.
    pipeline:
        The guardrail pipeline used for tool checks.
    name:
        Optional override for the tool name recorded in the ``ToolCall``.
        Defaults to ``fn.__name__``.
    """
    tool_name = name or fn.__name__
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)

        tool_call = ToolCall(name=tool_name, arguments=arguments)
        result = await pipeline.check_tool(tool_call)
        if result.blocked:
            raise GuardrailBlocked(result)

        return await fn(*args, **kwargs)

    return wrapper
