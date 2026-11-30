"""
Session 16 - Part 5 - The agent loop as a GRAPH with LangGraph (Gemini).

In Sessions 17-18 you write the tool loop by hand:  ask the model -> run its tools -> send results -> repeat.
LangGraph draws that same loop as a graph of NODES (steps) and EDGES (what happens next):

      START -> [agent] --(asked for a tool?)--> [tools] --+
                  ^                                        |
                  +----------------------------------------+
                  |
                  +--(no tool call)--> END

Why bother? Once the loop is a graph you get, for free: saved state you can resume, human-approval
pauses, branches and several agents - without rewriting the loop yourself.

Run:      python 03_agent_langgraph_gemini.py      (about 3 requests; needs: pip install langgraph)
Expected: each step of the graph (agent -> tools -> agent) and then the final answer.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import os
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from common.config import GEMINI_MODEL, gemini_client

gemini_client()                                   # checks that GEMINI_API_KEY is set (friendly message if not)


# STEP 1: tools - normal Python functions; the docstring is the description the model reads
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers exactly. Use it for any multiplication."""
    return a * b


@tool
def gst(amount: float) -> float:
    """Add 18% Indian GST to an amount in rupees."""
    return round(amount * 1.18, 2)


TOOLS = [multiply, gst]
llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=os.getenv("GEMINI_API_KEY")).bind_tools(TOOLS)


# STEP 2: the "agent" node - one model call that may ask for tools
def agent(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}


# STEP 3: build the graph - nodes plus edges
graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(TOOLS))           # runs whatever tools the model asked for
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)   # tool call? go to "tools" : go to END
graph.add_edge("tools", "agent")                   # after the tools, back to the model (the loop!)
app = graph.compile()

# STEP 4: run it and watch every step
question = "A team plan costs Rs 1,499 a month. What do 12 months cost including GST?"
for step in app.stream({"messages": [("user", question)]}, stream_mode="updates"):
    for node, update in step.items():
        msg = update["messages"][-1]
        calls = getattr(msg, "tool_calls", None)
        shown = f"asks for {[(c['name'], c['args']) for c in calls]}" if calls else (msg.text or str(msg.content))[:200]
        print(f"[{node}] {shown}")
