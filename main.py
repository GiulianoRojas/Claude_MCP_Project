import asyncio
import sys
import os
from dotenv import load_dotenv
from contextlib import AsyncExitStack

from mcp_client import MCPClient
from core.claude import Claude
from core.replicate_llm import ReplicateLLM

from core.cli_chat import CliChat
from core.cli import CliApp

load_dotenv()

# Anthropic Config
claude_model = os.getenv("CLAUDE_MODEL", "")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")

# Replicate Config
replicate_model = os.getenv("REPLICATE_MODEL", "")
replicate_api_token = os.getenv("REPLICATE_API_TOKEN", "")
llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()


def resolve_llm_service():
    if llm_provider == "replicate":
        assert replicate_model, (
            "Error: REPLICATE_MODEL cannot be empty when LLM_PROVIDER=replicate. Update .env"
        )
        assert replicate_api_token, (
            "Error: REPLICATE_API_TOKEN cannot be empty when LLM_PROVIDER=replicate. Update .env"
        )
        return ReplicateLLM(model=replicate_model)

    if llm_provider == "anthropic":
        assert claude_model, (
            "Error: CLAUDE_MODEL cannot be empty when LLM_PROVIDER=anthropic. Update .env"
        )
        assert anthropic_api_key, (
            "Error: ANTHROPIC_API_KEY cannot be empty when LLM_PROVIDER=anthropic. Update .env"
        )
        return Claude(model=claude_model)

    if replicate_api_token and replicate_model:
        return ReplicateLLM(model=replicate_model)

    assert claude_model, "Error: CLAUDE_MODEL cannot be empty. Update .env"
    assert anthropic_api_key, (
        "Error: ANTHROPIC_API_KEY cannot be empty. Update .env"
    )
    return Claude(model=claude_model)


async def main():
    llm_service = resolve_llm_service()

    server_scripts = sys.argv[1:]
    clients = {}

    command, args = (
        ("uv", ["run", "mcp_server.py"])
        if os.getenv("USE_UV", "0") == "1"
        else ("python", ["mcp_server.py"])
    )

    async with AsyncExitStack() as stack:
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args)
        )
        clients["doc_client"] = doc_client

        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            client = await stack.enter_async_context(
                MCPClient(command="uv", args=["run", server_script])
            )
            clients[client_id] = client

        chat = CliChat(
            doc_client=doc_client,
            clients=clients,
            claude_service=llm_service,
        )

        cli = CliApp(chat)
        await cli.initialize()
        await cli.run()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
