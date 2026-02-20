from tavily import AsyncTavilyClient

WEB_SEARCH_FUNCTION = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for places, attractions, or services in a city",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                }
            },
            "required": ["query"],
        },
    },
}


async def web_search(query: str) -> str:
    """Search the web for places and attractions in a city."""
    tavily = AsyncTavilyClient()
    response = await tavily.search(query=query, max_results=5)
    results = []
    for i, r in enumerate(response["results"], 1):
        results.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['content'][:200]}")
    return "\n\n".join(results)
