import ast
from pathlib import Path
import re
from typing import List, Tuple
from mcp.types import Prompt, PromptMessage
from anthropic.types import MessageParam

from core.chat import Chat
from core.claude import Claude
from mcp_client import MCPClient


class CliChat(Chat):
    def __init__(
        self,
        doc_client: MCPClient,
        clients: dict[str, MCPClient],
        claude_service: Claude,
    ):
        super().__init__(clients=clients, claude_service=claude_service)

        self.doc_client: MCPClient = doc_client

    async def list_prompts(self) -> list[Prompt]:
        return await self.doc_client.list_prompts()

    async def list_docs_ids(self) -> list[str]:
        doc_ids = self._doc_ids_from_server_script()
        if doc_ids:
            return doc_ids

        explicit_docs = set()
        for arg in getattr(self.doc_client, "_args", []):
            if isinstance(arg, str):
                explicit_docs.update(
                    re.findall(r"\b[\w\-]+\.(?:md|pdf|docx|txt)\b", arg)
                )

        return sorted(explicit_docs)

    def _doc_ids_from_server_script(self) -> list[str]:
        args = getattr(self.doc_client, "_args", [])
        script_candidates = [arg for arg in args if isinstance(arg, str)]

        for candidate in script_candidates:
            if not candidate.endswith(".py"):
                continue

            script_path = Path(candidate)
            if not script_path.is_absolute():
                script_path = Path.cwd() / script_path

            if not script_path.exists():
                continue

            try:
                source = script_path.read_text(encoding="utf-8")
                parsed = ast.parse(source)
            except Exception:
                continue

            for node in parsed.body:
                if not isinstance(node, ast.Assign):
                    continue

                has_docs_target = any(
                    isinstance(target, ast.Name) and target.id == "docs"
                    for target in node.targets
                )
                if not has_docs_target:
                    continue

                if not isinstance(node.value, ast.Dict):
                    continue

                keys = []
                for key in node.value.keys:
                    if isinstance(key, ast.Constant) and isinstance(
                        key.value, str
                    ):
                        keys.append(key.value)

                return sorted(keys)

        return []

    async def get_doc_content(self, doc_id: str) -> str:
        tool_result = await self._safe_read_doc_tool(doc_id)
        if not tool_result or tool_result.isError:
            raise ValueError(f"Unable to read document: {doc_id}")

        content_blocks = []
        for item in tool_result.content:
            if hasattr(item, "text") and isinstance(item.text, str):
                content_blocks.append(item.text)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                content_blocks.append(item["text"])

        return "\n".join(content_blocks)

    async def _safe_read_doc_tool(self, doc_id: str):
        call_tool = getattr(self.doc_client, "call_tool", None)
        if not callable(call_tool):
            return None

        try:
            return await call_tool("read_doc_contents", {"doc_id": doc_id})
        except Exception:
            return None

    async def get_prompt(
        self, command: str, doc_id: str
    ) -> list[PromptMessage]:
        return await self.doc_client.get_prompt(command, {"doc_id": doc_id})

    async def _extract_resources(self, query: str) -> str:
        mentions = {
            word[1:].strip(".,!?:;()[]{}\"'`")
            for word in query.split()
            if word.startswith("@")
        }
        explicit_docs = set(
            re.findall(r"\b[\w\-]+\.(?:md|pdf|docx|txt)\b", query)
        )
        candidate_docs = {doc for doc in (mentions | explicit_docs) if doc}

        mentioned_docs: list[Tuple[str, str]] = []

        for doc_id in candidate_docs:
            tool_result = await self._safe_read_doc_tool(doc_id)
            if not tool_result or tool_result.isError:
                continue

            content_blocks = []
            for item in tool_result.content:
                if hasattr(item, "text") and isinstance(item.text, str):
                    content_blocks.append(item.text)
                elif isinstance(item, dict) and isinstance(
                    item.get("text"), str
                ):
                    content_blocks.append(item["text"])

            if not content_blocks:
                continue

            mentioned_docs.append((doc_id, "\n".join(content_blocks)))

        return "".join(
            f'\n<document id="{doc_id}">\n{content}\n</document>\n'
            for doc_id, content in mentioned_docs
        )

    async def _process_command(self, query: str) -> bool:
        if not query.startswith("/"):
            return False

        words = query.split()
        command = words[0].replace("/", "")

        if len(words) < 2:
            return False

        try:
            messages = await self.doc_client.get_prompt(
                command, {"doc_id": words[1]}
            )
        except Exception:
            return False

        self.messages += convert_prompt_messages_to_message_params(messages)
        return True

    async def _process_query(self, query: str):
        if await self._process_command(query):
            return

        added_resources = await self._extract_resources(query)

        prompt = f"""
        The user has a question:
        <query>
        {query}
        </query>

        The following context may be useful in answering their question:
        <context>
        {added_resources}
        </context>

        Note the user's query might contain references to documents like "@report.docx". The "@" is only
        included as a way of mentioning the doc. The actual name of the document would be "report.docx".
        If the document content is included in this prompt, you don't need to use an additional tool to read the document.
        Answer the user's question directly and concisely. Start with the exact information they need. 
        Don't refer to or mention the provided context in any way - just use it to inform your answer.
        """

        self.messages.append({"role": "user", "content": prompt})


def convert_prompt_message_to_message_param(
    prompt_message: "PromptMessage",
) -> MessageParam:
    role = "user" if prompt_message.role == "user" else "assistant"

    content = prompt_message.content

    # Check if content is a dict-like object with a "type" field
    if isinstance(content, dict) or hasattr(content, "__dict__"):
        content_type = (
            content.get("type", None)
            if isinstance(content, dict)
            else getattr(content, "type", None)
        )
        if content_type == "text":
            content_text = (
                content.get("text", "")
                if isinstance(content, dict)
                else getattr(content, "text", "")
            )
            return {"role": role, "content": content_text}

    if isinstance(content, list):
        text_blocks = []
        for item in content:
            # Check if item is a dict-like object with a "type" field
            if isinstance(item, dict) or hasattr(item, "__dict__"):
                item_type = (
                    item.get("type", None)
                    if isinstance(item, dict)
                    else getattr(item, "type", None)
                )
                if item_type == "text":
                    item_text = (
                        item.get("text", "")
                        if isinstance(item, dict)
                        else getattr(item, "text", "")
                    )
                    text_blocks.append({"type": "text", "text": item_text})

        if text_blocks:
            return {"role": role, "content": text_blocks}

    return {"role": role, "content": ""}


def convert_prompt_messages_to_message_params(
    prompt_messages: List[PromptMessage],
) -> List[MessageParam]:
    return [
        convert_prompt_message_to_message_param(msg) for msg in prompt_messages
    ]
