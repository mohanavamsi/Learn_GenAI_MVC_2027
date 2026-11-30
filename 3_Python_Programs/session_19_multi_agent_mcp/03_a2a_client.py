"""
Session 19 - New in 2027 - Talk to another agent with A2A (Agent-to-Agent protocol).

This program plays the "client agent". It:
  1. starts the Quiz Writer agent (a2a_agent_server.py) as a separate web server
  2. DISCOVERS it by reading its Agent Card - name, skills, where to send tasks
  3. DELEGATES a task with a JSON-RPC "message/send" request
  4. reads the returned Task: its status and its artifacts (the result)
The client never sees how the other agent works inside (which LLM, which tools) - only the card and the task.
MCP (02_mcp_client_*.py) = agent -> tools.   A2A = agent -> agent.

Run:      python 03_a2a_client.py      (1 Gemini request, made by the Quiz Writer agent)
Expected: the agent card's skills, then a task with status "completed" and a 3-question quiz.
"""
import subprocess, sys, time, uuid
import pathlib
import requests

BASE = "http://localhost:9999"
HERE = pathlib.Path(__file__).resolve().parent

# STEP 1: start the other agent (in real life it runs somewhere else, owned by another team)
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "a2a_agent_server:app", "--port", "9999", "--log-level", "warning"],
                          cwd=HERE)
try:
    # STEP 2: discovery - read the Agent Card (wait a few seconds while the server starts)
    for _ in range(40):
        try:
            card = requests.get(f"{BASE}/.well-known/agent-card.json", timeout=2).json()
            break
        except requests.ConnectionError:
            time.sleep(0.5)
    else:
        sys.exit("The Quiz Writer agent did not start. Try by hand: uvicorn a2a_agent_server:app --port 9999")
    print(f"Found agent: {card['name']} - {card['description']}")
    for skill in card["skills"]:
        print(f"  skill '{skill['id']}': {skill['description']}")

    # STEP 3: delegate a task (JSON-RPC 2.0, method "message/send")
    request = {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {
        "role": "user", "kind": "message", "messageId": str(uuid.uuid4()),
        "parts": [{"kind": "text", "text": "Write a quiz about embeddings"}]}}}
    reply = requests.post(card["url"], json=request, timeout=120).json()

    # STEP 4: read the Task that came back
    if "error" in reply:
        sys.exit(f"The agent returned an error: {reply['error']}")
    task = reply["result"]
    print(f"\nTask {task['id'][:8]}...  status: {task['status']['state']}")
    for artifact in task["artifacts"]:
        for part in artifact["parts"]:
            print(f"\n[{artifact['name']}]\n{part['text']}")
finally:
    server.terminate()                       # stop the other agent when we're done
