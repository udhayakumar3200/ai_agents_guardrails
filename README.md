# guardrail-kit

A lightweight, zero-dependency guardrails framework for AI agents. Define safety policies in plain English, and let an LLM judge enforce them on inputs, outputs, and tool calls — automatically.

## Installation

```bash
pip install guardrail-kit
```

Requires Python 3.10+. The package has **zero dependencies** — bring your own LLM client.

## Quick Start

```python
import asyncio
from openai import AsyncOpenAI
from guardrail_kit import Guardrail, GuardrailBlocked, GuardrailPipeline, GuardedAgent

client = AsyncOpenAI()

# 1. Provide a judge — any async function that calls an LLM
async def judge(prompt: str) -> str:
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

# 2. Define your agent
class MyAgent:
    async def run(self, input: str) -> str:
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": input}],
        )
        return resp.choices[0].message.content

# 3. Build a pipeline with guardrails
pipeline = GuardrailPipeline(
    judge=judge,
    guardrails=[
        Guardrail(name="pii", policy="Block if the content contains PII.", on="input"),
        Guardrail(name="toxicity", policy="Block toxic language.", on="output"),
    ],
)

# 4. Wrap your agent — input/output checks happen automatically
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

A single safety rule: a name, a plain-English policy, and a stage (`"input"`, `"output"`, or `"tool"`).

```python
from guardrail_kit import Guardrail

no_pii = Guardrail(
    name="pii",
    policy="Block if the content contains email addresses, phone numbers, or SSNs.",
    on="input",
)
```

Policies support template variables via `with_params()`:

```python
from guardrail_kit import off_topic_guardrail

cooking_only = off_topic_guardrail.with_params(topic="cooking")
```

### GuardrailPipeline

Runs multiple guardrails against content using your LLM judge function.

```python
from guardrail_kit import GuardrailPipeline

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

Wraps an agent so guardrails run automatically on every call.

```python
from guardrail_kit import GuardedAgent

# Without tools — checks input and output
guarded = GuardedAgent(agent=my_agent, pipeline=pipeline)

# With tools — also guards every tool call automatically
guarded = GuardedAgent(agent=my_agent, pipeline=pipeline, tools=[search, send_email])
```

When `tools` is provided, each tool function is wrapped so that every call is checked against the pipeline before execution. The guarded tools are passed to the agent via the `tools` keyword argument.

Your agent just needs to satisfy one of these protocols:

```python
# Without tools
class Agent(Protocol):
    async def run(self, input: str) -> str: ...

# With tools
class ToolAgent(Protocol):
    async def run(self, input: str, *, tools: list) -> str: ...
```

### guard_tool

Wraps a single async tool function. Every call is checked before execution — if blocked, `GuardrailBlocked` is raised and the tool never runs.

```python
from guardrail_kit import guard_tool

async def delete_records(table: str) -> str:
    return f"Deleted from {table}"

safe_delete = guard_tool(delete_records, pipeline)
await safe_delete("users")  # pipeline.check_tool() runs first
```

Use the `name` parameter to override the tool name in the check:

```python
safe_delete = guard_tool(delete_records, pipeline, name="db_delete")
```

## Built-in Presets

Ready-to-use guardrails for common patterns:

| Preset | Stage | Policy |
|--------|-------|--------|
| `pii_guardrail` | input | Blocks PII (emails, phone numbers, SSNs, credit cards) |
| `prompt_injection_guardrail` | input | Blocks prompt injection attempts |
| `toxicity_guardrail` | output | Blocks toxic, hateful, or threatening language |
| `off_topic_guardrail` | input | Blocks off-topic content (use `with_params(topic=...)`) |

```python
from guardrail_kit import pii_guardrail, toxicity_guardrail, off_topic_guardrail

pipeline = GuardrailPipeline(
    judge=judge,
    guardrails=[
        pii_guardrail,
        toxicity_guardrail,
        off_topic_guardrail.with_params(topic="cooking"),
    ],
)
```

## How the Judge Works

The framework doesn't hardcode any detection logic. Each guardrail sends a structured prompt to your judge function:

```
You are a guardrail judge. Evaluate the following content against the policy.

Policy: Block if the content contains PII.

Content to evaluate:
My email is john@example.com

Respond with exactly two lines:
ACTION: PASS or FAIL or WARN
REASON: <brief explanation>
```

The response is parsed into a result with an action (`PASS`, `FAIL`, or `WARN`) and a reason. If parsing fails, it defaults to `FAIL` (safe by default).

You provide the judge, so you control which LLM is used, what model, and any configuration.

## Examples

See the [`examples/`](examples/) directory for complete working examples:

- **[City Guide Agent](examples/city_guide/)** — An agent that finds the best places in any city using Tavily web search, with guardrails on inputs, outputs, and tool calls.

To run the city guide example:

```bash
pip install openai python-dotenv tavily-python

# Set your API keys in .env
echo "OPENAI_API_KEY=your-key" >> .env
echo "TAVILY_API_KEY=your-key" >> .env

python -m examples.city_guide.main
```

## License

MIT
