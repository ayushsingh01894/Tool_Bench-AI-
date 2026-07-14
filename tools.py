"""
tools.py
Defines all LangChain tools available to the agent.
Each tool is intentionally simple so the tool-call trace in the UI is easy to follow.
"""

import math
import datetime
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Math tools
# ---------------------------------------------------------------------------

@tool
def add_numbers(a: float, b: float) -> str:
    """Add two numbers together."""
    return str(a + b)


@tool
def multiply_numbers(a: float, b: float) -> str:
    """Multiply two numbers together."""
    return str(a * b)


@tool
def divide_numbers(a: float, b: float) -> str:
    """Divide a by b. Returns an error message if b is 0."""
    if b == 0:
        return "Error: division by zero"
    return str(a / b)


@tool
def square_root(a: float) -> str:
    """Calculate the square root of a non-negative number."""
    if a < 0:
        return "Error: cannot take square root of a negative number"
    return str(math.sqrt(a))


# ---------------------------------------------------------------------------
# Utility tools
# ---------------------------------------------------------------------------

@tool
def get_current_time() -> str:
    """Get the current date and time."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def word_count(text: str) -> str:
    """Count the number of words in a given piece of text."""
    return str(len(text.split()))


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city (demo data, not live)."""
    fake_data = {
        "delhi": "32°C, hazy",
        "lucknow": "34°C, sunny",
        "mumbai": "29°C, humid",
        "bangalore": "24°C, rainy",
        "kolkata": "31°C, cloudy",
        "chennai": "33°C, humid",
    }
    return fake_data.get(city.lower().strip(), f"No demo weather data found for {city}")


# ---------------------------------------------------------------------------
# Live web search (no API key needed — uses DuckDuckGo)
# ---------------------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the web for current information on a topic and return a short summary of top results."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        lines = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            lines.append(f"- {title}: {body}")
        return "\n".join(lines)
    except Exception as e:
        return f"Search failed: {e}"


# ---------------------------------------------------------------------------
# Registry — grouped so the UI can show toggles by category
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "Math": [add_numbers, multiply_numbers, divide_numbers, square_root],
    "Utility": [get_current_time, word_count, get_weather],
    "Web": [web_search],
}


def get_all_tools():
    tools = []
    for group in TOOL_REGISTRY.values():
        tools.extend(group)
    return tools


def get_tools_by_names(names):
    all_tools = get_all_tools()
    return [t for t in all_tools if t.name in names]
