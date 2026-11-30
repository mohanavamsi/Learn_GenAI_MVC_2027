"""
Session 17 - The tool IMPLEMENTATIONS (normal Python functions) shared by both assistants.
The model never runs these itself - it only asks; our loop calls them.
"""
import ast, datetime, math, operator
import requests


def get_weather(city: str) -> dict:
    """Current weather from the free Open-Meteo API (no key needed)."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": city, "count": 1}, timeout=10).json()
    if not geo.get("results"):
        raise ValueError(f"City '{city}' not found. Check the spelling.")
    lat, lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
    w = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": lat, "longitude": lon, "current_weather": True}, timeout=10).json()["current_weather"]
    return {"city": city, "temp_c": w["temperature"], "wind_kmh": w["windspeed"]}


# A SAFE calculator: parses the expression instead of using eval() (never eval model output!)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Constant): return node.value
    if isinstance(node, ast.BinOp): return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp): return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS: return _CONSTS[node.id]
    if isinstance(node, ast.Call) and node.func.id in _FUNCS: return _FUNCS[node.func.id](*map(_eval, node.args))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> dict:
    return {"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)}


def get_time(timezone_offset_hours: float = 5.5) -> dict:
    now = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=timezone_offset_hours)
    return {"time": now.strftime("%Y-%m-%d %H:%M")}


IMPL = {"get_weather": get_weather, "calculator": calculator, "get_time": get_time}

# Tool DEFINITIONS: name + description + JSON schema. The description is a prompt - be specific!
SCHEMAS = [
    {"name": "get_weather",
     "description": "Get current weather (temperature in Celsius, wind speed) for any city. "
                    "Use whenever the user asks about current weather conditions.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. 'Chennai'"}},
                    "required": ["city"]}},
    {"name": "calculator",
     "description": "Evaluate a math expression exactly. Use for ANY arithmetic instead of computing mentally. "
                    "Supports + - * / ** sqrt sin cos log pi e.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. '(31-24)*1.8'"}},
                    "required": ["expression"]}},
    {"name": "get_time",
     "description": "Get the current date and time. Default timezone is IST (UTC+5.5).",
     "parameters": {"type": "object", "properties": {"timezone_offset_hours": {"type": "number"}}}},
]
