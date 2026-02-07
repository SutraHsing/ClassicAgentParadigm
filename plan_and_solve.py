import ast
from pyexpat.errors import messages

from llm_client import LLMClient
from openai.types.chat import ChatCompletionUserMessageParam

PLANNER_PROMPT = """
You are a top-tier planning expert. Your task is to break down the complex task into an action plan consisting of multiple steps.
Ensure each step in this plan is an independent and executable subtask and is arranged in a strict logical order.
Your output must be a Pyton list in a code block where each step is a string describing a subtask.
For example:
Question: You can only climb 1 step or 2 steps at a time on a staircase. How many distinct ways are there to reach the 20th step?
```python
[
    "1. Identify the recurrence rule: Analyze the number of ways to reach the first few steps and derive a general recurrence formula.",
    "2. ...",
    "3. ...",
    "4. ...",
]
```

Now Plan for the following question:
Question: {question}

"""


class Planner:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def plan(self, question: str) -> list[str]:
        prompt = PLANNER_PROMPT.format(question=question)

        messages = [ChatCompletionUserMessageParam(role="user", content=prompt)]

        response = self.llm_client.think(messages)

        try:
            plan_str = response.split("```python")[1].split("```")[0].strip()
            plan = ast.literal_eval(plan_str)
            return plan if isinstance(plan, list) else []
        except (ValueError, SyntaxError, IndexError) as e:
            print(f"Failed to parse plan: {e}")
            print(f"the original response from Planner is {response}")
            return []
        except Exception as e:
            print("Unexpected error: {e}")
            return []


EXECUTOR_PROMPT = """
You are a top-tier execution expert. Your task is to solve the problem step by step in strict accordance with the given plan.
There will be the original question, the complete plan, as well as the steps and results completed so far.
Please focus on solving the CURRENT step and output only the final answer for that step, without any explanation or dialogue.

Question: {question}

Complete Plan: {plan}

History steps and results: {history}

Current step: {current_step}

Please output the answer on the current step: 
"""


class Executor:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def execute_plan(self, question: str, plan: list[str]) -> str:
        history = ""
        response = None

        for i, step in enumerate(plan):
            print(f"Step {i+1} out of {len(plan)}: {step}")
            prompt = EXECUTOR_PROMPT.format(
                question=question,
                plan=plan,
                history=history if history else "None",
                current_step=step,
            )

            messages = [ChatCompletionUserMessageParam(role="user", content=prompt)]

            response = self.llm_client.think(messages) or ""

            history += f"Step {i+1}: {step}\nResult: {response}\n\n"

            print(f"Result: {response}\n\n")

        final_answer = response
        return final_answer

class PlanAndSolveAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        self.planner = Planner(self.llm_client)
        self.executor = Executor(self.llm_client)

    def run(self, question: str):
        print("Planning...")
        plan = self.planner.plan(question)
        if not plan:
            print("Failed to plan")
            return

        print(f"Plan: {plan}")

        final_answer = self.executor.execute_plan(question, plan)
        print(f"Final answer: {final_answer}")

if __name__ == "__main__":
    try:
        client = LLMClient()
        agent = PlanAndSolveAgent(client)
        agent.run("一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？")

    except Exception as e:
        print(e)
