from typing import Any

from openai.types.chat import ChatCompletionUserMessageParam

from llm_client import LLMClient


class Memory:
    def __init__(self):
        self.records: list[dict[str, Any]] = []

    def add_record(self, record_type: str, content: str):
        self.records.append({"type": record_type, "content": content})
        print(f"added record, type: {record_type}, content: {content}")

    def get_trajectory(self) -> str:
        trajectory = ""
        for record in self.records:
            trajectory += f"{record['type']}:\n{record['content']}\n"
        return trajectory.strip()

    def get_latest_answer(self) -> str | None:
        for record in reversed(self.records):
            if record["type"] == "answer":
                return record["content"]
        return None


INITIAL_PROMPT = """
You are a senior Python expert. Please write a Python function according to the following requirements:
Your code must include a complete signature, a docstring, and comply with the PEP8 coding standards.

Task: {task}

Now output the codes directly without including any additional explanations.
"""

REFLECT_PROMPT = """
You are a extremely rigorous code review expert and senior algorithm programmer with the most demanding standards for code performance.
Your task is to review the following Python code and focus on identifying its major bottlenecks in algorithmic efficiency.

Original Task: {task}

Code to review: {code}

Please analyze the time complexity of the code and consider whether there is an **algorithmically superior** solution to significantly improve performance.
If such a solution exists, clearly point out the deficiencies of the current algorithm and propose specific, feasible improved algorithm suggestions.
Only state "No improvement needed" if the code is already algorithmically optimal.

Please output your feedback directly without any additional explanations.
"""

REFINEMENT_PROMPT = """
You are an senior Python expert. You are refining your code according to a code review expert's feedback.

Original Task: {task}

Initial Code: {code}

Reviewer's Feedback: {feedback}

Enhance the code based on the reviewer's feedback.
Your code must include a complete signature, a docstring, and comply with the PEP8 coding standards.

Now output the codes directly without including any additional explanations.
"""


class ReflectAgent:
    def __init__(self, llm_client: LLMClient, memory: Memory, max_iterations: int = 3):
        self.llm_client = llm_client
        self.memory = memory
        self.max_iterations = max_iterations

    def run(self, task: str):
        print(f"running {task}")
        print("first try")
        response = self.llm_client.think(
            [
                ChatCompletionUserMessageParam(
                    role="user",
                    content=INITIAL_PROMPT.format(task=task)
                )
            ]
        )
        self.memory.add_record("answer", response)

        i = 0
        while i < self.max_iterations:
            i += 1
            print(f"iteration {i}")

            reflect_prompt = REFLECT_PROMPT.format(
                task=task,
                code=self.memory.get_latest_answer(),
            )
            reflection = self.llm_client.think(
                [
                    ChatCompletionUserMessageParam(
                        role="user",
                        content=reflect_prompt
                    )
                ]
            )
            if reflection == "No improvement needed":
                print("no improvement needed")
                print(f"final answer: {self.memory.get_latest_answer()}")
                return

            self.memory.add_record("reflection", reflection)

            refine_prompt = REFINEMENT_PROMPT.format(
                task=task,
                code=self.memory.get_latest_answer(),
                feedback=reflection,
            )
            refined_code = self.llm_client.think([
                ChatCompletionUserMessageParam(
                    role="user",
                    content=refine_prompt
                )
            ])
            self.memory.add_record("answer", refined_code)

        if i == self.max_iterations:
            print("exceed the maximum number of iterations")

        print(f"final answer: {self.memory.get_latest_answer()}")


if __name__ == "__main__":
    llm_client = LLMClient()
    memory = Memory()
    agent = ReflectAgent(llm_client, memory)
    agent.run("编写一个Python函数，找出1到n之间所有的素数 (prime numbers)。")
