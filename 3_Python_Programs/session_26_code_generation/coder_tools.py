"""
Session 26 - Tools for the mini coding agent, with SAFETY built in:
  * files can only be written inside workspace/ (path check = a tiny sandbox)
  * tests run with a timeout
"""
import pathlib, subprocess, sys

WORK = pathlib.Path(__file__).with_name("workspace")
WORK.mkdir(exist_ok=True)


def safe(path):
    p = (WORK / path).resolve()
    if WORK.resolve() not in p.parents:
        raise ValueError("Path outside workspace is not allowed")
    return p


def write_file(path, content):
    target = safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)     # allow nested paths like tests/test_app.py
    target.write_text(content, encoding="utf-8")
    return f"Wrote {path}"


def read_file(path):
    return safe(path).read_text(encoding="utf-8")


def run_tests():
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short"], cwd=WORK,
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "Tests timed out after 60 seconds (is there an infinite loop?)."
    return (r.stdout + r.stderr)[-3000:]          # last 3000 chars are enough for the model


IMPL = {"write_file": write_file, "read_file": read_file, "run_tests": run_tests}


def run_tool(name, args):
    """Run one tool. Errors (a blocked path, a missing file...) go back to the model as text,
    so the agent can correct itself instead of the whole program crashing (Session 17)."""
    try:
        return IMPL[name](**args)
    except Exception as e:
        return f"Error: {e}"
SCHEMAS = [
    {"name": "write_file", "description": "Create or overwrite a file in the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
    {"name": "read_file", "description": "Read a file from the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "run_tests", "description": "Run pytest in the workspace and return the output.",
     "parameters": {"type": "object", "properties": {}}},
]
SYSTEM = ("You are a careful Python developer. Write the tests first if none exist, then implement, "
          "then run the tests. Iterate until all tests pass. Never weaken or delete tests.")
TASK = ("Create `intervals.py` with `merge_intervals(list[tuple[int,int]]) -> list[tuple[int,int]]` that merges "
        "overlapping intervals. Write thorough pytest tests in `test_intervals.py` (empty input, touching intervals, "
        "unsorted input, nested intervals), then make them pass.")
