"""
Session 19 - Part 5 - Use the MCP server's tools from an OpenAI-powered app.

The app is the MCP HOST: it starts notes_server.py, asks it for its tool list,
converts those tools to OpenAI function tools, and forwards the model's calls to the server.

Run: python 02_mcp_client_openai.py
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio, json, pathlib, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from common.config import async_openai_client, OPENAI_MODEL

SERVER = StdioServerParameters(command=sys.executable, args=[str(pathlib.Path(__file__).with_name("notes_server.py"))])
client = async_openai_client()


async def main():
    async with stdio_client(SERVER) as (read, write), ClientSession(read, write) as session:
        await session.initialize()                                        # MCP handshake
        mcp_tools = (await session.list_tools()).tools                     # discover tools
        tools = [{"type": "function", "name": t.name, "description": t.description,
                  "parameters": t.inputSchema} for t in mcp_tools]
        print("Tools from MCP server:", [t.name for t in mcp_tools])

        for q in ["Save a note for session 6: self-attention uses queries, keys and values.",
                  "What did I note about attention?"]:
            items = [{"role": "user", "content": q}]
            while True:
                r = await client.responses.create(model=OPENAI_MODEL, input=items, tools=tools)
                calls = [o for o in r.output if o.type == "function_call"]
                if not calls:
                    print(f"\nYou: {q}\nBot: {r.output_text}"); break
                items += r.output
                for c in calls:
                    result = await session.call_tool(c.name, json.loads(c.arguments))   # forward to MCP server
                    text = "\n".join(getattr(x, "text", "") for x in result.content)
                    print(f"  -> MCP {c.name}: {text[:80]}")
                    items.append({"type": "function_call_output", "call_id": c.call_id, "output": text})

asyncio.run(main())
