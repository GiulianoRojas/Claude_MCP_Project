from dataclasses import dataclass
from types import SimpleNamespace
import os

import replicate


@dataclass
class ReplicateMessage:
    content: list
    stop_reason: str | None = None


class ReplicateLLM:
    def __init__(self, model: str):
        self.model = model
        self.input_key = os.getenv("REPLICATE_INPUT_KEY", "prompt")

    def add_user_message(self, messages: list, message):
        user_message = {
            "role": "user",
            "content": message.content if hasattr(message, "content") else message,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        assistant_message = {
            "role": "assistant",
            "content": message.content if hasattr(message, "content") else message,
        }
        messages.append(assistant_message)

    def text_from_message(self, message) -> str:
        if isinstance(message, str):
            return message

        content = getattr(message, "content", [])
        text_blocks = []

        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_blocks.append(block.get("text", ""))
            elif hasattr(block, "type") and getattr(block, "type") == "text":
                text_blocks.append(getattr(block, "text", ""))

        return "\n".join(text_blocks)

    def _to_prompt(self, messages, system=None) -> str:
        prompt_parts = []

        if system:
            prompt_parts.append(f"System:\n{system}")

        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")

            if isinstance(content, list):
                text = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text.append(part.get("text", ""))
                    elif hasattr(part, "type") and getattr(part, "type") == "text":
                        text.append(getattr(part, "text", ""))
                content = "\n".join(text)

            prompt_parts.append(f"{role.capitalize()}:\n{content}")

        prompt_parts.append("Assistant:")
        return "\n\n".join(prompt_parts)

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ):
        prompt = self._to_prompt(messages, system=system)

        model_input = {
            self.input_key: prompt,
            "temperature": temperature,
        }

        if stop_sequences:
            model_input["stop_sequences"] = stop_sequences

        output = replicate.run(self.model, input=model_input)

        if output is None:
            text = ""
        elif isinstance(output, str):
            text = output
        elif isinstance(output, list):
            text = "".join(str(chunk) for chunk in output)
        else:
            text = "".join(str(chunk) for chunk in output)

        message = ReplicateMessage(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
        )
        return message
