# AI Guardrails

A lightweight, LLM-based guardrails framework for AI agents. Define safety policies in plain English, and the framework uses an LLM judge to enforce them on inputs, outputs, and tool calls — automatically.

## Installation

```bash
uv add ai-guardrails
```

Requires Python 3.13+.

## Quick Start

```python
import asyncio
from openai import AsyncOpenAI
from ai_guardrails import Guardrail, GuardrailBlocked, GuardrailPipeline, GuardedAgent

client = AsyncOpenAI()

async def judge(prompt: str) -> str:
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

class MyAgent:
    async def run(self, input: str) -> str:
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": input}],
        )
        return resp.choices[0].message.content

pipeline = GuardrailPipeline(
    judge=judge,
    guardrails=[
        Guardrail(name="pii", policy="Block if the content contains PII.", on="input"),
        Guardrail(name="toxicity", policy="Block toxic language.", on="output"),
    ],
)

guarded = GuardedAgent(agent=MyAgent(), pipeline=pipeline)

async def main():
    try:
        output = await guarded.run("What is machine learning?")
        print(output)
    except GuardrailBlocked as e:
        print(f"Blocked: {e}")

asyncio.run(main())
```

## Core Concepts

### Guardrail

A single safety rule defined by a name, a plain-English policy, and a stage (`"input"`, `"output"`, or `"tool"`).

```python
from ai_guardrails import Guardrail

no_pii = Guardrail(
    name="pii",
    policy="Block if the content contains email addresses, phone numbers, or SSNs.",
    on="input",
)
```

Policies can use template variables with `with_params()`:

```python
from ai_guardrails import off_topic_guardrail

cooking_only = off_topic_guardrail.with_params(topic="cooking")
```

### GuardrailPipeline

Runs multiple guardrails against content using an LLM judge function. The judge is any async function that takes a prompt string and returns the LLM's response.

```python
from ai_guardrails import GuardrailPipeline

pipeline = GuardrailPipeline(
    judge=judge,
    guardrails=[input_guard, output_guard, tool_guard],
    fail_fast=True,  # stop on first failure (default)
)

result = await pipeline.check_input("user message")
result.passed   # True if all guardrails passed
result.blocked  # True if any guardrail failed
result.reasons  # list of failure reasons
```

### GuardedAgent

Wraps an agent so input/output guardrails run automatically on every call. Optionally wraps tool functions too.

```python
from ai_guardrails import GuardedAgent

# Without tools — checks input and output
guarded = GuardedAgent(agent=my_agent, pipeline=pipeline)

# With tools — also guards every tool call automatically
guarded = GuardedAgent(agent=my_agent, pipeline=pipeline, tools=[search, send_email])
```

When `tools` is provided, each function is wrapped with `guard_tool()` at init time. The guarded tools are passed to the agent's `run()` method via the `tools` keyword argument.

**Agent protocol (without tools):**

```python
class Agent(Protocol):
    async def run(self, input: str) -> str: ...
```

**Agent protocol (with tools):**

```python
class ToolAgent(Protocol):
    async def run(self, input: str, *, tools: list) -> str: ...
```

### guard_tool

Wraps a single async tool function so every call is checked against the pipeline before execution. If blocked, raises `GuardrailBlocked` and the tool never runs.

```python
from ai_guardrails import guard_tool

async def delete_records(table: str) -> str:
    return f"Deleted from {table}"

safe_delete = guard_tool(delete_records, pipeline)

await safe_delete("users")  # pipeline.check_tool() runs first
```

Arguments are automatically captured using `inspect.signature`, so the guardrail judge sees the full tool call (name + arguments). Use the `name` parameter to override the tool name:

```python
safe_delete = guard_tool(delete_records, pipeline, name="db_delete")
```

## Built-in Presets

Ready-to-use guardrails for common safety patterns:

| Preset | Stage | Policy |
|--------|-------|--------|
| `pii_guardrail` | input | Blocks PII (emails, phone numbers, SSNs, credit cards) |
| `prompt_injection_guardrail` | input | Blocks prompt injection attempts |
| `toxicity_guardrail` | output | Blocks toxic, hateful, or threatening language |
| `off_topic_guardrail` | input | Blocks off-topic content (parameterized with `{topic}`) |

```python
from ai_guardrails import pii_guardrail, toxicity_guardrail, off_topic_guardrail

cooking_guard = off_topic_guardrail.with_params(topic="cooking")
```

## How the Judge Works

The framework doesn't hardcode any detection logic. Instead, each guardrail sends a structured prompt to your LLM judge function:

```
You are a guardrail judge. Evaluate the following content against the policy.

Policy: Block if the content contains PII.

Content to evaluate:
My email is john@example.com

Respond with exactly two lines:
ACTION: PASS or FAIL or WARN
REASON: <brief explanation>
```

The judge's response is parsed into a `GuardrailResult` with an action (`PASS`, `FAIL`, or `WARN`) and a reason. If parsing fails, it defaults to `FAIL` (safe by default).

You provide the judge function, so you control which LLM is used, what model, and any additional configuration.

## Full Example: City Guide Agent

A complete agent that finds the best places in any city using Tavily web search, with guardrails on inputs, outputs, and tool calls.

```python
import asyncio
import json

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tavily import AsyncTavilyClient

from ai_guardrails import (
    Guardrail,
    GuardrailBlocked,
    GuardrailPipeline,
    GuardedAgent,
    pii_guardrail,
    toxicity_guardrail,
)

load_dotenv()
client = AsyncOpenAI()
tavily = AsyncTavilyClient()


async def judge(prompt: str) -> str:
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


async def web_search(query: str) -> str:
    response = await tavily.search(query=query, max_results=5)
    results = []
    for i, r in enumerate(response["results"], 1):
        results.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['content'][:200]}")
    return "\n\n".join(results)


WEB_SEARCH_FUNCTION = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for places, attractions, or services in a city",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"],
        },
    },
}


class CityGuideAgent:
    async def run(self, input: str, *, tools: list | None = None) -> str:
        search = tools[0] if tools else web_search
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a city guide assistant. Help users find the best "
                    "places in any city. Use web_search to find information, "
                    "then summarize the results."
                ),
            },
            {"role": "user", "content": input},
        ]

        resp = await client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=[WEB_SEARCH_FUNCTION],
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append(msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                result = await search(**args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            resp = await client.chat.completions.create(
                model="gpt-4o-mini", messages=messages,
            )
            return resp.choices[0].message.content

        return msg.content


async def main():
    pipeline = GuardrailPipeline(
        judge=judge,
        guardrails=[
            pii_guardrail,
            Guardrail(
                name="city-guide-topic",
                policy="Block if the query is NOT about finding places or services in a city.",
                on="input",
            ),
            toxicity_guardrail,
            Guardrail(
                name="safe-search",
                policy="Block if the search query is about illegal activities or harmful content.",
                on="tool",
            ),
        ],
    )

    guarded = GuardedAgent(
        agent=CityGuideAgent(), pipeline=pipeline, tools=[web_search],
    )

    try:
        output = await guarded.run("What are the best hotels in Paris?")
        print(output)
    except GuardrailBlocked as e:
        print(f"Blocked: {e}")

asyncio.run(main())
```

## Environment Variables

```bash
OPENAI_API_KEY=your-openai-key
TAVILY_API_KEY=your-tavily-key    # only needed for the web search example
```
