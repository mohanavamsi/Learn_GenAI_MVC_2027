"""Session 17 homework - solution (Gemini): to-do tools with human confirmation for deletes."""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json, pathlib, time
from google.genai import types
from common.config import gemini_client, gemini_config, GEMINI_MODEL

DB = pathlib.Path(__file__).with_name("todo.json")
load = lambda: json.loads(DB.read_text()) if DB.exists() else []


def add_todo(task: str): t = load(); t.append(task); DB.write_text(json.dumps(t)); return {"ok": True, "count": len(t)}
def list_todos(): return {"todos": load()}
def delete_todo(index: int):
    t = load()
    if input(f"  Model wants to delete '{t[int(index)]}'. Allow? y/n: ").lower() != "y":   # human in the loop
        return {"ok": False, "reason": "user declined"}
    t.pop(int(index)); DB.write_text(json.dumps(t)); return {"ok": True}


IMPL = {"add_todo": add_todo, "list_todos": list_todos, "delete_todo": delete_todo}
decls = [types.FunctionDeclaration(name="add_todo", description="Add a task to the to-do list.",
                                   parameters={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}),
         types.FunctionDeclaration(name="list_todos", description="List all tasks with their 0-based index.",
                                   parameters={"type": "object", "properties": {}}),
         types.FunctionDeclaration(name="delete_todo", description="Delete a task by its 0-based index.",
                                   parameters={"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]})]
config = gemini_config(tools=[types.Tool(function_declarations=decls)],
                       automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
client = gemini_client()
contents = []
while (q := input("\nYou: ").strip()):
    contents.append(types.Content(role="user", parts=[types.Part(text=q)]))
    while True:
        r = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        contents.append(r.candidates[0].content)
        if not r.function_calls:
            print("Bot:", r.text); break
        parts = []
        for c in r.function_calls:
            t0 = time.time(); out = IMPL[c.name](**c.args)
            print(f"  [log] {c.name}({dict(c.args)}) -> {out} in {time.time() - t0:.2f}s")
            parts.append(types.Part.from_function_response(name=c.name, response={"result": out}))
        contents.append(types.Content(role="user", parts=parts))
