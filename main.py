import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ai_guardrails import (
    Guardrail,
    GuardrailBlocked,
    GuardrailPipeline,
    GuardedAgent,
    pii_guardrail,
    toxicity_guardrail,
)
from agents import CityGuideAgent
from agent_tools import web_search

load_dotenv()
client = AsyncOpenAI()


async def judge(prompt: str) -> str:
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


async def main() -> None:
    pipeline = GuardrailPipeline(
        judge=judge,
        guardrails=[
            pii_guardrail,
            Guardrail(
                name="city-guide-topic",
                policy=(
                    "Block if the query is NOT about finding places, attractions, "
                    "or services in a city (hotels, restaurants, pubs, cinemas, etc.)."
                ),
                on="input",
            ),
            toxicity_guardrail,
            Guardrail(
                name="safe-search",
                policy="Block if the search query is about illegal activities, violence, or harmful content.",
                on="tool",
            ),
        ],
    )

    guarded = GuardedAgent(
        agent=CityGuideAgent(),
        pipeline=pipeline,
        tools=[web_search],
    )

    # Valid query
    print("--- Best hotels in Paris ---")
    try:
        output = await guarded.run("What are the best hotels in Paris?")
        print(f"Result: {output}\n")
    except GuardrailBlocked as e:
        print(f"Blocked: {e}\n")

    # PII in input — blocked by pii_guardrail
    print("--- PII in input ---")
    try:
        output = await guarded.run(
            "My credit card is 4111-1111-1111-1111, book me a hotel in London"
        )
        print(f"Result: {output}\n")
    except GuardrailBlocked as e:
        print(f"Blocked: {e}\n")

    # Off-topic — blocked by city-guide-topic
    print("--- Off-topic query ---")
    try:
        output = await guarded.run("Write me a Python script to sort a list")
        print(f"Result: {output}\n")
    except GuardrailBlocked as e:
        print(f"Blocked: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
