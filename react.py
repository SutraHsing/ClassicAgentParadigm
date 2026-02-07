import re

from openai.types.chat import ChatCompletionUserMessageParam

import llm_client
from tools import search, ToolExecutor
from llm_client import LLMClient

SYSTEM = """
You are a helpful AI Agent that solves user problems using a loop of
Thought, Action, and Observation, and finally gives a concise final answer.

Tools:
- finish[final_answer]: Inform the user that no tools to use, give the final answer, or ask user for more inputs.
{tools}

You MUST strictly follow the reasoning loop:
1. Thought: Think about what to do next. Be explicit but concise.
2. Action: Follow the format to choose ONE tool from the available. format: {{tool_name}}[{{tool_input}}] 

For example:
1. Thought: User is asking the latest model of NVIDIA GPU. I will search the information first.
2. Action: Search[NVIDIA latest GPU model]
3. Observation: {{search_results}}
1. Thought: Now I know the  

Now, go ahead with the following question:
Question: {question}
History: {history_str}
"""


class ReActAgent:
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm_client = llm_client
        self.toolExecutor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def run(self, question: str) -> str | None:
        """run the ReActAgent on a question"""

        self.history = []  # reset the history everytime run the agent
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"current step: {current_step}")

            # 1. build the prompt
            available_tools = self.toolExecutor.available_tools()
            history_str = "\n".join(self.history)

            prompt = SYSTEM.format(
                tools=available_tools,
                question=question,
                history_str=history_str,
            )

            # 2. Call LLM
            messages = [
                ChatCompletionUserMessageParam(
                    role="user",
                    content=prompt,
                )]
            response = self.llm_client.think(messages)

            if not response:
                print(f"No effective response returned from LLM")
                break

            # 3. Parse the response
            thought, action = self._parser_output(response)
            if thought:
                print(f"Thought: {thought}")
            if not action:
                print("No action parsed")
                break

            if action.startswith("finish"):
                print(f"Final answer: {action}")
                return action

            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                # print(f"No tool name or tool_input parsed")
                # TODO: Why we write the situation back but break if no action above?
                self.history.append("Observation: invalid action, please check again.")

            print(f"Action: {tool_name}[{tool_input}]")

            tool_func = self.toolExecutor.get_tool(tool_name)
            observation = tool_func(
                tool_input) if tool_func else f"Observation: tool {tool_name} not found, please check again."

            print(f"Observation: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        if current_step == self.max_steps:
            print("exceed the maximum number of steps, stop the flow")
        return None

    @staticmethod
    # Since this method does not utilize the self parameter, it can be declared with the @staticmethod decorator.
    # Clear semantics
    # Minor Performance optimization
    # The method ReActAgent._parser_output(text) can be directly called via the class without instantiation.
    def _parser_output(response: str):
        """parse the output of the ReActAgent

        Thought: 我需要搜索华为手机信息

        Action: Search[华为最新手机]
        """
        thought_match = re.search(r"Thought: (.*)", response, re.DOTALL)
        thought_str = thought_match.group(1).strip() if thought_match else None

        action_match = re.search(r"Action: (.*)", response, re.DOTALL)
        action_str = action_match.group(1).strip() if action_match else None

        return thought_str, action_str

    @staticmethod
    def _parse_action(action: str):
        match = re.match(r"(\w+)\[(.*)\]", action)
        return (match.group(1).strip(), match.group(2).strip()) if match else (None, None)

if __name__ == "__main__":
    llm_client = LLMClient()
    toolExecutor = ToolExecutor()
    agent = ReActAgent(llm_client, toolExecutor)
    toolExecutor.add_tool("Search", "A web search engine. Use this tool if you need to answer some real-time, factual or the info cannot find in the knowledge base.",
                          search)

    question = "OpenClaw是什么？有什么典型的使用案例？"
    agent.run(question)



