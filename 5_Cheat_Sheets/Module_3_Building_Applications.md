# Module 3 Cheat Sheet: Building Applications (Sessions 13-19)

## Embeddings and vector databases (Session 13)

| Choice | Rule |
|---|---|
| Same model | Embed documents and queries with the **same** model; changing it means re-embedding everything |
| Similarity | Normalise vectors, then dot product = cosine similarity |
| Exact search | NumPy is fine up to about 100K vectors |
| Large scale | A vector DB with an ANN index (HNSW): Chroma, pgvector, Qdrant, Pinecone... |
| Exact codes like "XR-2291" | **Hybrid search**: BM25 + vectors, merged with RRF: `score = sum of 1/(60 + rank)` |

## RAG in two pipelines (Session 14)

```
INDEX (once):  load files -> split into chunks (with overlap) -> embed -> store with metadata (source, page)
QUERY (each):  question -> embed -> top-k chunks -> prompt: <documents>...</documents> + question -> cited answer
```
System prompt: "Answer ONLY from the documents. If it's not there, say you couldn't find it. Cite [source p.page]."

## When RAG goes wrong (Session 15)

| Symptom | Likely fix |
|---|---|
| The right chunk is not retrieved | better chunking, hybrid search, query rewriting, more k |
| Retrieved, but ranked low | **rerank** with a cross-encoder (retrieve 20, keep 4) |
| Follow-up questions fail | rewrite them into standalone queries using the chat history |
| Retrieved, but the answer is wrong | improve the prompt; check faithfulness |
| Answers about **tables** fail | one chunk per table row that repeats the column names (`pdfplumber`); or let a multimodal model read the page |

**Measure it:** recall@k and MRR for retrieval; an LLM judge for correctness and faithfulness.

## Frameworks (Session 16)
Plain Python: full control, easiest to debug. LangChain: integrations and streaming. LlamaIndex: the fewest lines
for document RAG. **LangGraph**: the agent loop as a graph (agent node, tools node, a conditional edge back) with
saved state and human-approval steps. Learn the plain version first; the framework is plumbing.

## Tool use: the loop (Session 17)

```
messages = [user question]
loop:
    reply = model(messages, tools)
    if no tool calls in reply: return reply.text           # final answer
    for each call: result = run_function(call.name, call.args)    # YOUR code runs it
    messages += reply + results                            # send results back, then ask again
```
Write tool descriptions like prompts. Never `eval()` model output. Return errors to the model so it can recover.

## Agents and workflows (Session 18)

| Use | When |
|---|---|
| Workflow (routing, parallel, evaluator-optimizer) | the steps are known in advance: start here |
| Agent (model chooses the steps) | open-ended tasks with an unknown number of steps |

**Guardrails:** a step limit, a token budget, "never invent URLs", human approval for risky actions.

## MCP and A2A (Session 19)

| | MCP | A2A |
|---|---|---|
| Connects | an app/agent to **tools and data** | an agent to **other agents** |
| Discover | `list_tools()` | `GET /.well-known/agent-card.json` |
| Call | `call_tool(name, args)` | JSON-RPC `message/send`, which returns a Task |
| Server offers | tools, resources, prompts | skills (in the Agent Card) |

`mcp dev notes_server.py` opens the MCP Inspector. The course uses `mcp[cli]>=1.2,<2`.
