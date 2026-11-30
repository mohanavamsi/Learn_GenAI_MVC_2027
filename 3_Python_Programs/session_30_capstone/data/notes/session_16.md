title: Frameworks - LangChain, LlamaIndex & When You Don't Need Them
module: Module 3 - Building Applications

# Session Overview

The GenAI ecosystem is full of frameworks promising to make LLM apps easy: LangChain, LangGraph, LlamaIndex, Haystack, DSPy, the Claude Agent SDK and more. Today we look at what each offers, rebuild our RAG app with LangChain and LlamaIndex, and develop judgment for when a framework helps and when plain Python is the better choice.

## Learning Objectives

- Understand the problems GenAI frameworks solve
- Know the main frameworks and their sweet spots
- Build a RAG chain with LangChain (LCEL)
- Build a RAG index with LlamaIndex in a few lines (optional deep-dive)
- Rebuild the agent loop from Sessions 17-18 as a graph with LangGraph
- Decide between framework and no-framework approaches
- Use observability tools (tracing) for LLM apps

## Prerequisites

- Sessions 11, 14, 15
- `pip install langchain langchain-openai langchain-google-genai langchain-community langchain-chroma langchain-huggingface llama-index llama-index-llms-openai llama-index-llms-google-genai llama-index-embeddings-huggingface`

## 60-Minute Session Plan

| Time | Segment | What happens |
|---|---|---|
| 00:00 - 05:00 | Hook | Same RAG app: 80 lines vs 15 lines - which is better? |
| 05:00 - 12:00 | The framework landscape | What problems frameworks solve; main options |
| 12:00 - 22:00 | LangChain concepts | Models, prompts, parsers, retrievers, LCEL, LangGraph |
| 22:00 - 27:00 | LlamaIndex (optional) | Loaders, indexes, query engines |
| 27:00 - 37:00 | Hands-on 1 | RAG with LangChain (LlamaIndex version optional); compare with plain Python |
| 37:00 - 50:00 | Hands-on 2 | The agent loop as a graph with LangGraph |
| 50:00 - 55:00 | Decision guide & observability | When to use what; tracing tools |
| 55:00 - 60:00 | Recap & quiz | Quiz, homework, Session 17 preview |

---

# Part 1 - Hook (00:00 - 05:00)

> Welcome back to MVC! In Session 14 we built RAG in about 80 lines of plain Python. Today I'll show the same app in 15 lines with LlamaIndex. So should you always use a framework? Not necessarily. Frameworks save time but add abstraction, dependencies and debugging difficulty. By the end of today you'll know exactly when to reach for one.

# Part 2 - The Framework Landscape (05:00 - 12:00)

## Problems frameworks solve

- **Integrations:** hundreds of connectors for document loaders, vector DBs, LLM providers.
- **Standard interfaces:** switch models or vector stores by changing one line.
- **Common patterns:** RAG, agents, memory, structured output, pre-built.
- **Orchestration:** chaining steps, branching, retries, streaming.
- **Observability:** tracing every step for debugging.

## The main players

| Framework | Focus | Sweet spot |
|---|---|---|
| LangChain | General LLM app building blocks and integrations | Rapid prototyping with many integrations |
| LangGraph | Stateful, graph-based agent workflows | Complex multi-step agents with loops, branching, human-in-the-loop |
| LlamaIndex | Data ingestion, indexing and retrieval | RAG over many document types; advanced retrieval |
| Haystack | Production search and RAG pipelines | Explicit pipeline components |
| DSPy | Programming (not prompting) LLMs; optimizes prompts automatically | Systematic prompt optimization against metrics |
| Claude Agent SDK | Building agents on the same harness as Claude Code | Agents that use tools, files, and code |
| OpenAI Agents SDK, Google ADK | Provider agent frameworks | Agents tied to those ecosystems |
| Pydantic AI, Instructor | Type-safe structured outputs and agents | Python developers who like typed code |
| Vercel AI SDK | TypeScript/JS LLM apps | Web apps and streaming UIs |

!! Frameworks change fast and break APIs between versions. Pin versions in requirements.txt and tell viewers which version you used on screen.

# Part 3 - LangChain Concepts (12:00 - 22:00)

| Component | Role |
|---|---|
| Chat models | Unified interface to LLMs (`ChatOpenAI`, `ChatGoogleGenerativeAI`, `ChatOllama`) |
| Prompt templates | Parameterized prompts |
| Output parsers | Turn model text into strings, JSON, Pydantic objects |
| Document loaders | PDFs, web pages, Notion, Google Drive... |
| Text splitters | Recursive, token-based, Markdown-aware chunking |
| Embeddings & vector stores | Unified interfaces to embedding models and DBs |
| Retrievers | Anything that returns documents for a query |
| LCEL | LangChain Expression Language: compose steps with the pipe operator `|` |

```
chain = prompt | model | parser        # each step's output feeds the next
chain.invoke({"question": "..."})
```

## LangGraph in one picture

LangGraph models an app as a **graph**: nodes are steps (LLM calls, tools), edges decide what runs next, and a shared **state** flows through. Loops and conditional edges make it suited to agents (Session 18).

```
[START] -> [retrieve] -> [grade documents] --relevant--> [generate] -> [END]
                               |
                          not relevant
                               v
                        [rewrite query] -> back to [retrieve]
```

# Part 4 - LlamaIndex Concepts, Optional Deep-Dive (22:00 - 27:00)

| Component | Role |
|---|---|
| Readers / loaders | `SimpleDirectoryReader` loads PDFs, docx, txt, markdown from a folder |
| Nodes | Chunks with metadata and relationships |
| Indexes | `VectorStoreIndex`, summary index, knowledge-graph index |
| Retrievers & postprocessors | Top-k, rerankers, filters |
| Query engines | Retrieval + synthesis in one object |
| Chat engines | Conversational query engines with memory |

# Part 5 - Hands-on 1: RAG with a Framework (27:00 - 37:00)

## Demo 1: RAG with LangChain

```
# 3_Python_Programs/session_16_frameworks/01_rag_langchain_openai.py
# Gemini version: 01_rag_langchain_gemini.py
import pathlib
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from common.config import OPENAI_MODEL, openai_client

openai_client()                                 # validates that OPENAI_API_KEY is set
DOCS = pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics" / "data" / "docs"

docs = PyPDFDirectoryLoader(str(DOCS)).load()                                             # 1. load
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150).split_documents(docs)   # 2. chunk
store = Chroma.from_documents(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))      # 3. embed + store
retriever = store.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. Cite [source p.page]. If the answer isn't there, say you don't know."),
    ("human", "<context>{context}</context>\n\nQuestion: {question}"),
])


def format_docs(docs):
    return "\n\n".join(f'[{pathlib.Path(d.metadata["source"]).name} p.{d.metadata.get("page", 0) + 1}]\n{d.page_content}'
                       for d in docs)


chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()}
         | prompt | ChatOpenAI(model=OPENAI_MODEL, temperature=0) | StrOutputParser())

print(chain.invoke("How many leave days do employees get?"))
for piece in chain.stream("Summarize the travel policy."):          # streaming comes for free
    print(piece, end="", flush=True)
print()
```

## Demo 2 (optional): RAG with LlamaIndex

```
# 3_Python_Programs/session_16_frameworks/02_rag_llamaindex_openai.py
# Gemini version: 02_rag_llamaindex_gemini.py
import pathlib
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from common.config import OPENAI_MODEL, openai_client

openai_client()
DOCS = pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics" / "data" / "docs"
# STEP 1: choose the LLM and the (free, local) embedding model
Settings.llm = OpenAI(model=OPENAI_MODEL, temperature=0)
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# STEP 2: load + chunk + embed + index the PDFs in one line
index = VectorStoreIndex.from_documents(SimpleDirectoryReader(str(DOCS)).load_data())
# STEP 3: retrieve the top 4 chunks and answer
resp = index.as_query_engine(similarity_top_k=4).query("How many leave days do employees get?")
print(resp)
for s in resp.source_nodes:
    print(f"- {s.metadata.get('file_name')} p.{s.metadata.get('page_label')} (score {s.score:.2f})")
```

## Compare the three versions

| | Plain Python (Session 14) | LangChain | LlamaIndex |
|---|---|---|---|
| Lines of code | ~80 | ~30 | ~12 |
| Control over each step | Full | High | Medium (more defaults) |
| Swapping providers | Manual | One line | One line |
| Debugging | Read your own code | Learn abstractions; use tracing | Learn abstractions |
| Dependencies | Few | Many | Many |
| Best when | Simple app, full control, long-lived production | Many integrations, chains, LangGraph agents | Document-heavy RAG |

# Part 6 - Hands-on 2: The Agent Loop as a Graph with LangGraph (37:00 - 50:00)

In Sessions 17-18 you write the agent loop by hand: ask the model, run its tools, send the results back, repeat.
LangGraph draws that same loop as a **graph**: **nodes** are steps, **edges** decide what happens next, and a shared
**state** (the message list) flows through.

```
START -> [agent] --(asked for a tool?)--> [tools] --+
            ^                                        |
            +----------------------------------------+
            +--(no tool call)--> END
```

```
# 3_Python_Programs/session_16_frameworks/03_agent_langgraph_openai.py  (the key part; Gemini: 03_agent_langgraph_gemini.py)
@tool
def gst(amount: float) -> float:
    """Add 18% Indian GST to an amount in rupees."""      # the docstring is what the model reads
    return round(amount * 1.18, 2)

graph = StateGraph(MessagesState)
graph.add_node("agent", agent)                          # one model call that may ask for tools
graph.add_node("tools", ToolNode(TOOLS))                 # runs the requested tools
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)   # tool call? -> "tools", otherwise -> END
graph.add_edge("tools", "agent")                        # back to the model: the loop
app = graph.compile()
```

Tested output for "A team plan costs Rs 1,499 a month. What do 12 months cost including GST?":

```
[agent] asks for [('multiply', {'a': 1499, 'b': 12})]
[tools] 17988.0
[agent] asks for [('gst', {'amount': 17988})]
[tools] 21225.84
[agent] The cost for 12 months including GST is Rs 21,225.84.
```

**What the graph buys you:** saved state you can pause and resume (checkpointers), human-approval steps before
risky tools, branches, and several agents in one graph, without rewriting the loop. **What it costs:** another
abstraction to learn and debug. Build the loop by hand first (Session 17), then reach for a graph when you need those features.

!! Draw the graph on screen next to the Session 17 while-loop. Learners should see they are the same thing.

# Part 7 - Decision Guide & Observability (50:00 - 55:00)

## When to use a framework

- You need many **integrations** (loaders, vector stores) quickly.
- You're building complex **stateful agents** with branching (LangGraph).
- You're **prototyping** and want to try many options fast.
- Your team already standardizes on one.

## When plain Python (plus the provider SDK) is better

- The app is a few LLM calls with clear logic.
- You need **full control** over prompts, retries and token usage.
- You want **fewer dependencies** and easier upgrades.
- You're learning: building it yourself first teaches you what frameworks hide.

> Anthropic's own engineering advice on building agents is to start with the simplest solution, often direct API calls, and only add frameworks or complexity when it clearly improves results. If you use a framework, make sure you understand the code underneath.

## Observability: tracing your LLM app

Tracing records every step (prompt, retrieved docs, model output, latency, tokens, cost) so you can debug and evaluate.

| Tool | Notes |
|---|---|
| LangSmith | Deep integration with LangChain/LangGraph; works standalone too |
| Langfuse | Open source; self-hostable; framework-agnostic |
| Arize Phoenix | Open source; OpenTelemetry-based tracing and evals |
| Weights & Biases Weave | Tracing plus experiment tracking |
| OpenTelemetry | Vendor-neutral standard (GenAI semantic conventions); hands-on in Session 29 |

# Part 8 - Recap & Quiz (55:00 - 60:00)

## Key takeaways

- Frameworks provide integrations, standard interfaces, patterns and orchestration.
- LangChain/LCEL composes steps with pipes; LangGraph builds stateful agent graphs.
- LlamaIndex specializes in data ingestion and retrieval.
- Simple apps often don't need a framework; complexity should earn its place.
- Add tracing early: it's the debugger for LLM apps.

## Quiz

1. Name two benefits and two costs of using a GenAI framework.
2. What does the `|` operator do in LCEL?
3. Which framework is designed for stateful graph-based agents?
4. When might plain Python be the better choice?
5. What does an observability/tracing tool record?

### Answers

1. Benefits: integrations, quick prototyping, swappable components, built-in patterns. Costs: abstraction, dependency churn, harder debugging, less control.
2. Pipes the output of one runnable into the next to compose a chain.
3. LangGraph.
4. For simple apps, when full control and few dependencies matter, or when learning.
5. Every step's inputs, outputs, latency, token usage and cost, for debugging and evaluation.

## Homework

1. Rebuild your RAG app in LangChain or LlamaIndex and compare answers on your test set.
2. Add Langfuse or LangSmith tracing and inspect one full trace.
3. Write a short pros/cons note: which approach will you use for your capstone and why?

## Next session

> Session 17: Tool use and function calling. How LLMs call your functions, APIs and databases to take real actions: the foundation of every AI agent. See you on MVC!
