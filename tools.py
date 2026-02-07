import json
import os
from typing import Any, Callable

from dotenv import load_dotenv
from serpapi import SerpApiClient

load_dotenv()

def search(query: str) -> str:
    """
    Search Google using SerpApi and return the most relevant answer.

    Prioritizes: answer_box_list > answer_box > knowledge_graph > organic_results
    Returns error message or "no answer found" if no results available.
    """
    client = SerpApiClient(
        {
            "engine": "google",
            "api_key": os.getenv("SERPAPI_API_KEY"),
            "q": query,
            "hl": "zh-cn",  # language
            "gl": "cn"  # country
        }
    )

    try:
        results = client.get_dict()
    except Exception as e:
        return f"Search failed: {str(e)}"

    try:
        # Refer to the doc: https://serpapi.com/direct-answer-box-api
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        elif "answer_box" in results:
            return results["answer_box"].get("result", json.dumps(results["answer_box"]))
        elif "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            # https://serpapi.com/knowledge-graph
            return results["knowledge_graph"]["description"]
        elif "organic_results" in results and results["organic_results"]:
            snippets = [f"{i + 1}. {res.get("title")}: {res.get("snippet")}" for i, res in
                        enumerate(results["organic_results"][:3])]
            return "\n".join(snippets)
    except Exception as e:
        return f"Search failed: {str(e)}"

    return f"no answer found"


class ToolExecutor:

    def __init__(self):
        self.tools: dict[str, dict[str, Any]] = {}

    def add_tool(self, name: str, description: str, func: Callable) -> None:
        self.tools[name] = {"description": description, "func": func}

    def get_tool(self, name: str) -> Callable | None:
        return self.tools.get(name, {}).get("func")

    def available_tools(self) -> str:
        return "\n".join([f"- {name}: {info}" for name, info in self.tools.items()])


if __name__ == "__main__":
    toolExecutor = ToolExecutor()

    toolExecutor.add_tool("Search",
                          "A web search engine. Use this tool if you need to answer some real-time, factual or the info cannot find in the knowledge base.",
                          search)

    print("Available tools:")
    print(toolExecutor.available_tools())

    # question list:
    # 英伟达最新的GPU型号是什么
    # What is the latest NVIDIA GPU Model?
    q = "英伟达最新的GPU型号是什么"
    print(q)
    s = toolExecutor.get_tool("Search")
    if s:
        print("Got the tool, running...")
        a = s(q)
        print("Observation:")
        print(a)
    else:
        print("No tool found")
