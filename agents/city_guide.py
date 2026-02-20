import json

from openai import AsyncOpenAI

from agent_tools.web_search import WEB_SEARCH_FUNCTION, web_search


class CityGuideAgent:
    """Agent that finds the best places in a city using web search."""

    def __init__(self) -> None:
        self.client = AsyncOpenAI()

    async def run(self, input: str, *, tools: list | None = None) -> str:
        search = tools[0] if tools else web_search

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a city guide assistant. Help users find the best "
                    "places — hotels, pubs, cinemas, restaurants, parks, etc. — "
                    "in any city. Use the web_search tool to find information, "
                    "then summarize the results clearly for the user."
                ),
            },
            {"role": "user", "content": input},
        ]

        resp = await self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=[WEB_SEARCH_FUNCTION],
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append(msg)
            for tool_call in msg.tool_calls:
                args = json.loads(tool_call.function.arguments)
                result = await search(**args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

            resp = await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
            )
            return resp.choices[0].message.content

        return msg.content
