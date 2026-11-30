"""
Session 19 - Part 5 - Use the MCP server's tools from a Gemini-powered app.

The google-genai SDK accepts an MCP ClientSession directly as a tool:
it lists the server's tools and calls them automatically (automatic function calling).
Compare with 02_mcp_client_openai.py, where we write that loop by hand.

Run:      python 02_mcp_client_gemini.py
Expected: the tool list, then the bot saves a note and finds it again (see notes.json).
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from common.config import gemini_client, GEMINI_MODEL

# The MCP server is a separate Python program. We start it and talk to it over stdin/stdout.
SERVER = StdioServerParameters(command=sys.executable, args=[str(pathlib.Path(__file__).with_name("notes_server.py"))])
client = gemini_client()


async def main():
    # STEP 1: start the server and open an MCP session with it
    async with stdio_client(SERVER) as (read, write), ClientSession(read, write) as session:
        await session.initialize()                                          # MCP handshake

        # STEP 2: discover what the server offers
        print("Tools from MCP server:", [t.name for t in (await session.list_tools()).tools])

        for q in ["Save a note for session 6: self-attention uses queries, keys and values.",
                  "What did I note about attention?"]:
            # STEP 3: pass the live MCP session as a tool. The SDK lists the server's tools and calls them
            # automatically. Use a plain dict here: the SDK deep-copies config OBJECTS, and an open
            # MCP connection can't be copied.
            r = await client.aio.models.generate_content(model=GEMINI_MODEL, contents=q,
                                                         config={"tools": [session]})
            print(f"\nYou: {q}\nBot: {r.text}")

asyncio.run(main())
