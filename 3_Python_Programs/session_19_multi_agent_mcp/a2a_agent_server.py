"""
Session 19 - New in 2027 - An A2A (Agent-to-Agent) server: the "Quiz Writer" agent.

MCP connects an agent to TOOLS. A2A connects an agent to OTHER AGENTS - possibly built by another team,
in another language, with another LLM. Each A2A agent:
  1. publishes an AGENT CARD at /.well-known/agent-card.json  (who am I, what skills, where to call me)
  2. accepts tasks as JSON-RPC 2.0 requests, method "message/send"
  3. answers with a Task: a status ("completed", "failed"...) and artifacts (the results)

This is a small, hand-written version of the protocol so you can see every field (like the manual tool
loop in Session 17). In real projects the official SDK (pip install a2a-sdk) handles it for you.

Run:   started automatically by 03_a2a_client.py - or by hand:  uvicorn a2a_agent_server:app --port 9999
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import uuid
from fastapi import FastAPI, Request
from common.config import gemini_client, gemini_config, GEMINI_MODEL

app = FastAPI(title="Quiz Writer agent (A2A)")
PORT = 9999

# STEP 1: the Agent Card - a public "business card" other agents read to discover this agent
AGENT_CARD = {
    "protocolVersion": "0.3.0",
    "name": "Quiz Writer",
    "description": "Writes short multiple-choice quizzes about any AI topic.",
    "url": f"http://localhost:{PORT}/",
    "version": "1.0.0",
    "capabilities": {"streaming": False},
    "defaultInputModes": ["text/plain"],
    "defaultOutputModes": ["text/plain"],
    "skills": [{"id": "write_quiz", "name": "Write a quiz",
                "description": "Given a topic, returns 3 multiple-choice questions with answers.",
                "tags": ["education", "quiz"], "examples": ["Write a quiz about embeddings"]}],
}


@app.get("/.well-known/agent-card.json")
def agent_card():
    return AGENT_CARD


def write_quiz(topic):
    """The agent's actual work. Inside, it can use any LLM - callers never need to know which."""
    r = gemini_client().models.generate_content(
        model=GEMINI_MODEL, config=gemini_config(max_output_tokens=600),
        contents=f"Write 3 short multiple-choice questions (A-D) about: {topic}. Put the answers at the end.")
    return r.text or "(no quiz produced)"


# STEP 2: the task endpoint - JSON-RPC 2.0, method "message/send"
@app.post("/")
async def rpc(request: Request):
    req = await request.json()
    if req.get("method") != "message/send":
        return {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32601, "message": "Method not found"}}
    message = req["params"]["message"]
    text = " ".join(p.get("text", "") for p in message.get("parts", []) if p.get("kind") == "text")
    task_id, context_id = str(uuid.uuid4()), message.get("contextId") or str(uuid.uuid4())
    try:
        quiz, state = write_quiz(text), "completed"
    except Exception as e:                                # report failure in the task status, don't crash
        quiz, state = f"Error: {e}", "failed"
    # STEP 3: reply with a Task: its status + the result as an artifact
    return {"jsonrpc": "2.0", "id": req.get("id"), "result": {
        "kind": "task", "id": task_id, "contextId": context_id,
        "status": {"state": state},
        "artifacts": [{"artifactId": str(uuid.uuid4()), "name": "quiz", "parts": [{"kind": "text", "text": quiz}]}],
    }}
