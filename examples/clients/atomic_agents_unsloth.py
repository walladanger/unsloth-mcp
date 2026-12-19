"""Atomic Agents with the local Unsloth model and the unsloth-mcp tools.

Run in the agent project's own virtual environment, not unsloth-mcp's (Atomic Agents pins
an older MCP SDK):

    pip install atomic-agents openai instructor
    set UNSLOTH_API_KEY=sk-unsloth-...      (PowerShell: $env:UNSLOTH_API_KEY = "sk-unsloth-...")
    python atomic_agents_unsloth.py

Start unsloth-mcp first and load a model (control panel at http://127.0.0.1:8765/).
"""

import asyncio
import os

import instructor
from atomic_agents import AgentConfig, AtomicAgent, BasicChatInputSchema, BasicChatOutputSchema
from atomic_agents.connectors.mcp import MCPTransportType, fetch_mcp_tools
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import OpenAI

MCP_URL = os.environ.get("UNSLOTH_MCP_URL", "http://127.0.0.1:8765/mcp")
MODEL_URL = os.environ.get("UNSLOTH_BASE_URL", "http://127.0.0.1:8888/v1")

# 1. Control.
# fetch_mcp_tools turns the unsloth-mcp tools (server_status, load_model, unload_model, chat,
# ...) into Atomic Agents tools you can hand to an agent. Their replies are free-form JSON
# objects, which Atomic Agents' generated output schemas currently drop, so read results
# with call_unsloth() below when your code needs them.
tools = {t.mcp_tool_name: t for t in fetch_mcp_tools(MCP_URL, MCPTransportType.HTTP_STREAM)}
print("unsloth-mcp tools:", ", ".join(sorted(tools)))


def call_unsloth(tool: str, **args) -> dict:
    """Call one unsloth-mcp tool and return its full result."""

    async def _call() -> dict:
        async with streamable_http_client(MCP_URL) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(tool, args)
                if res.isError:
                    raise RuntimeError(res.content[0].text if res.content else tool + " failed")
                return res.structuredContent or {}

    return asyncio.run(_call())


info = call_unsloth("connection_info")
print("loaded models:", [(m["instance"], m["state"], m["model_id"]) for m in info["models"]])
ready = [m["model_id"] for m in info["models"] if m["state"] == "ready" and m["model_id"]]
MODEL_ID = os.environ.get("UNSLOTH_MODEL") or (ready[0] if ready else "local")

# 2. Inference: an agent that runs on the local model through its OpenAI-compatible API.
#    Local servers need instructor's JSON mode instead of the tools protocol.
client = instructor.from_openai(
    OpenAI(base_url=MODEL_URL, api_key=os.environ.get("UNSLOTH_API_KEY", "none")),
    mode=instructor.Mode.JSON,
)
agent = AtomicAgent[BasicChatInputSchema, BasicChatOutputSchema](
    config=AgentConfig(client=client, model=MODEL_ID)
)

if __name__ == "__main__":
    reply = agent.run(BasicChatInputSchema(chat_message="Say hello in five words."))
    print("model:", reply.chat_message)
