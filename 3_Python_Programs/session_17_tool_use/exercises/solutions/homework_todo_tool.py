"""
Session 17 homework - solution (Gemini): to-do tools with human confirmation before deletes.

  * add_todo / list_todos / delete_todo are normal Python functions, stored in todo.json
  * delete_todo asks YOU in the terminal before deleting (human in the loop)
  * every tool call is logged with its inputs, output and latency
  * bad requests (e.g. a task number that doesn't exist) go back to the model as an error

Run: python homework_todo_tool.py      (try: "add buy milk", "what's on my list?", "delete the first task")
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json, time
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

DB = pathlib.Path(__file__).with_name("todo.json")


# ---------- STEP 1: the tools ----------
def load():
    return json.loads(DB.read_text(encoding="utf-8")) if DB.exists() else []


def save(todos):
    DB.write_text(json.dumps(todos, ensure_ascii=False), encoding="utf-8")


def add_todo(task: str):
    todos = load()
    todos.append(task)
    save(todos)
    return {"ok": True, "count": len(todos)}


def list_todos():
    return {"todos": [{"index": i, "task": t} for i, t in enumerate(load())]}


def delete_todo(index: int):
    todos, index = load(), int(index)
    if not 0 <= index < len(todos):                                 # never trust the model's numbers
        return {"ok": False, "error": f"No task at index {index}. There are {len(todos)} tasks."}
    if input(f"  Model wants to delete '{todos[index]}'. Allow? y/n: ").strip().lower() != "y":   # human in the loop
        return {"ok": False, "reason": "user declined"}
    todos.pop(index)
    save(todos)
    return {"ok": True}


IMPL = {"add_todo": add_todo, "list_todos": list_todos, "delete_todo": delete_todo}

# ---------- STEP 2: what the model sees ----------
decls = [types.FunctionDeclaration(name="add_todo", description="Add a task to the to-do list.",
                                   parameters={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}),
         types.FunctionDeclaration(name="list_todos", description="List all tasks with their 0-based index.",
                                   parameters={"type": "object", "properties": {}}),
         types.FunctionDeclaration(name="delete_todo", description="Delete a task by its 0-based index. Call list_todos first.",
                                   parameters={"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]})]
config = gemini_config(tools=[types.Tool(function_declarations=decls)],
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
client = gemini_client()

# ---------- STEP 3: the chat + tool loop ----------
contents = []
while (q := input("\nYou (Enter to quit): ").strip()):
    contents.append(types.Content(role="user", parts=[types.Part(text=q)]))
    for _ in range(6):                                              # guardrail: at most 6 tool rounds
        r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        contents.append(r.candidates[0].content)
        if not r.function_calls:
            print("Bot:", r.text)
            break
        parts = []
        for c in r.function_calls:
            t0 = time.time()
            try:
                out = IMPL[c.name](**(c.args or {}))
            except Exception as e:                                  # errors go back to the model
                out = {"error": f"{type(e).__name__}: {e}"}
            print(f"  [log] {c.name}({dict(c.args or {})}) -> {out} in {time.time() - t0:.2f}s")
            parts.append(types.Part.from_function_response(name=c.name, response={"result": out}))
        contents.append(types.Content(role="user", parts=parts))
