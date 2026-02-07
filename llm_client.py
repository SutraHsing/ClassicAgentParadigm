import os
from openai import OpenAI
from dotenv import load_dotenv
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam
)

load_dotenv(verbose=True)


class LLMClient:
    def __init__(
            self,
            model: str = None,
            api_key: str = None,
            base_url: str = None,
            timeout: int = None
    ):
        self.model = model or os.getenv("LLM_MODEL_ID")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.timeout = timeout or os.getenv("LLM_TIMEOUT", 60)

        if not all([self.model, self.api_key, self.base_url]):
            raise ValueError("model, api_key, and base_url must be provided in .env file")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    def think(self, messages: list[ChatCompletionMessageParam], temperature: float = 0.7) -> str | None:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            collected_content = []
            for chunk in response:
                if chunk.choices[0].delta.content:
                    print(chunk.choices[0].delta.content, end="")
                    collected_content.append(chunk.choices[0].delta.content)

            print("")  # New line after streaming
            return "".join(collected_content)
        except Exception as e:
            print(f"Error during streaming chat completion: {e}")
            return None

    def __str__(self):
        return f"AIAgent(model={self.model}, base_url={self.base_url}, timeout={self.timeout})"


if __name__ == '__main__':
    agent = LLMClient()

    exampleMessages = [
        ChatCompletionSystemMessageParam(
            role="system",
            content="You are a helpful assistant that writes Python codes."),
        ChatCompletionUserMessageParam(
            role="user", content="Write a quick sort algorithm."),
    ]
    print(agent)
    r = agent.think(exampleMessages)
    print(f"response: {r}")
