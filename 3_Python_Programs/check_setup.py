"""
MVC - Learning Generative AI in 30 Sessions : SETUP CHECKER

Run this whenever something doesn't work:
    python check_setup.py            checks your computer (free, no API calls)
    python check_setup.py --online   also sends ONE tiny test request to each provider
    python check_setup.py --models   lists the model names your keys can use (free)

Every line shows [OK], [WARN] or [FAIL], and every problem comes with the fix.
"""
import importlib
import importlib.metadata
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
problems = 0


def ok(msg):
    print(f"  [OK]   {msg}")


def warn(msg, fix):
    print(f"  [WARN] {msg}\n         -> {fix}")


def fail(msg, fix):
    global problems
    problems += 1
    print(f"  [FAIL] {msg}\n         -> {fix}")


def explain_api_error(e, provider):
    """Reuse the plain-English explanations from common/config.py (falls back to the raw error)."""
    try:
        from common.config import _explain
        explained = _explain(e)
    except Exception:
        explained = None
    if explained:
        title, _, fix = explained
        return f"{provider}: {title}", fix.replace("\n  ", "\n            ")
    return f"{provider}: {type(e).__name__}: {str(e)[:150]}", "Check the key, the model name in .env, and your internet/proxy"


print("\n=== 1. Python ===")
v = sys.version_info
if v >= (3, 10):
    ok(f"Python {v.major}.{v.minor}.{v.micro}")
else:
    fail(f"Python {v.major}.{v.minor} is too old", "Install Python 3.12 from https://www.python.org/downloads/")

in_venv = sys.prefix != sys.base_prefix
if in_venv:
    ok("The course environment (.venv) is active")
else:
    warn("The course environment (.venv) is NOT active - packages may be missing",
         r"Windows: .\.venv\Scripts\Activate.ps1    macOS/Linux: source .venv/bin/activate")

print("\n=== 2. Packages ===")
BASIC = {"openai": "openai", "google.genai": "google-genai", "dotenv": "python-dotenv", "numpy": "numpy",
         "pydantic": "pydantic", "tiktoken": "tiktoken", "matplotlib": "matplotlib"}
LATER = {  # module: (sessions that need it, file that installs it)
    "sentence_transformers": ("Sessions 4, 13-15, 30", "requirements.txt"),
    "chromadb": ("Sessions 13-15, 23, 30", "requirements.txt"),
    "streamlit": ("Sessions 14, 29, 30", "requirements.txt"),
    "fastapi": ("Session 29", "requirements.txt"),
    "uvicorn": ("Session 29", "requirements.txt"),
    "rank_bm25": ("Sessions 13, 30", "requirements.txt"),
    "mcp": ("Session 19", "requirements.txt"),
    "torch": ("Sessions 3, 5-7, 20-25", "requirements-gpu.txt"),
}
missing = []
for module, package in BASIC.items():
    try:
        importlib.import_module(module)
    except ImportError:
        missing.append(package)
if missing:
    fail(f"Missing basic packages: {', '.join(missing)}",
         "Run the setup script again (see GETTING_STARTED.md, step 4), or: pip install -r requirements-basic.txt")
else:
    ok("All basic packages are installed (enough for Sessions 1, 2, 8-12 and the Session 7 calculator)")
for module, (used_in, req_file) in LATER.items():
    try:
        importlib.import_module(module)
        ok(f"{module} installed")
    except Exception:
        print(f"  [--]   {module} not installed yet (needed for {used_in}; later: pip install -r {req_file})")

# mcp 2.x renamed FastMCP, so the Session 19 server would not start.
try:
    if int(importlib.metadata.version("mcp").split(".")[0]) >= 2:
        fail("mcp 2.x is installed, but Session 19 is written for mcp 1.x",
             'pip install "mcp[cli]>=1.2,<2"')
except importlib.metadata.PackageNotFoundError:
    pass

print("\n=== 3. API keys (.env file) ===")
env_file = ROOT / ".env"
if env_file.exists():
    ok(f".env file found at {env_file}")
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except ImportError:
        pass
elif os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY"):
    ok("No .env file, but keys are set as environment variables (that works too)")
else:
    fail(".env file not found", "Copy .env.example to .env (the setup script does this) and paste your keys into it")

keys = {"OPENAI_API_KEY": ("sk-", "https://platform.openai.com/api-keys"),   # OpenAI keys start with "sk-"
        "GEMINI_API_KEY": ("", "https://aistudio.google.com/apikey")}
have_any = False
for name, (prefix, url) in keys.items():
    value = os.getenv(name, "").strip().strip('"')
    if not value:
        print(f"  [--]   {name} is empty (only needed for the *_{name.split('_')[0].lower()}.py programs) - get one at {url}")
    elif not value.startswith(prefix) or " " in value or len(value) < 20:
        warn(f"{name} looks wrong" + (f" (it should start with '{prefix}')" if prefix else "") + " - too short or contains spaces",
             "Copy the key again from the website and paste it right after the = sign, with no quotes or spaces")
    else:
        have_any = True
        ok(f"{name} is set (ends with ...{value[-4:]})")
if not have_any:
    fail("No API key is set yet", "You need at least ONE key. A free Gemini key is the easiest: https://aistudio.google.com/apikey")

if "--online" in sys.argv:
    print("\n=== 4. Test requests (one tiny call each) ===")
    if os.getenv("OPENAI_API_KEY"):
        try:
            from common.config import openai_client, OPENAI_MODEL
            r = openai_client().with_options(timeout=30, max_retries=0).responses.create(
                model=OPENAI_MODEL, input="Reply with the single word: ready", max_output_tokens=16)
            ok(f"OpenAI ({OPENAI_MODEL}) answered: {r.output_text.strip()!r}")
        except Exception as e:
            fail(*explain_api_error(e, "OpenAI"))
    if os.getenv("GEMINI_API_KEY"):
        try:
            from google import genai
            from common.config import GEMINI_MODEL
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"timeout": 30_000})   # keep a reference while the call runs
            r = client.models.generate_content(model=GEMINI_MODEL, contents="Reply with the single word: ready")
            ok(f"Gemini ({GEMINI_MODEL}) answered: {(r.text or '').strip()!r}")
        except Exception as e:
            fail(*explain_api_error(e, "Gemini"))
elif "--models" in sys.argv:
    print("\n=== 4. Models your keys can use (listing is free) ===")
    if os.getenv("GEMINI_API_KEY"):
        try:
            from google import genai
            from common.config import GEMINI_MODEL, GEMINI_EMBED_MODEL
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"timeout": 30_000})
            chat, embed = [], []
            for m in client.models.list():
                name = m.name.removeprefix("models/")
                actions = m.supported_actions or []
                if "generateContent" in actions and "gemini" in name and not any(
                        w in name for w in ("tts", "image", "audio", "live", "robotics", "computer-use")):
                    chat.append(name)
                if "embedContent" in actions:
                    embed.append(name)
            print("  Gemini text models:", ", ".join(sorted(chat)))
            print("  Gemini embedding models:", ", ".join(sorted(embed)))
            print(f"  Your .env uses GEMINI_MODEL={GEMINI_MODEL}, GEMINI_EMBED_MODEL={GEMINI_EMBED_MODEL}")
            print("  Tip: each model has its own free daily limit. Models tested with the course: gemini-3.5-flash-lite\n"
                  "       (the default), gemini-3.1-flash-lite, gemini-3-flash-preview, gemini-2.5-flash. A listed model can still be\n"
                  "       closed to new accounts: set it in .env, then run  python check_setup.py --online  to test it.")
        except Exception as e:
            fail(*explain_api_error(e, "Gemini"))
    if os.getenv("OPENAI_API_KEY"):
        try:
            from common.config import openai_client, OPENAI_MODEL
            ids = sorted(m.id for m in openai_client().with_options(timeout=30, max_retries=0).models.list())
            chat = [i for i in ids if i.startswith(("gpt-", "o")) and not any(
                w in i for w in ("audio", "realtime", "transcribe", "tts", "image", "search"))]
            print("  OpenAI chat models:", ", ".join(chat))
            print(f"  Your .env uses OPENAI_MODEL={OPENAI_MODEL}")
        except Exception as e:
            fail(*explain_api_error(e, "OpenAI"))
else:
    print("\n(Tips:  python check_setup.py --online  tests your keys with one tiny request each.\n"
          "        python check_setup.py --models  lists the model names your keys can use.)")

print("\n" + ("All good - you're ready! Try:  cd session_01_what_is_genai  then  python 01_first_call_gemini.py"
              if problems == 0 else f"{problems} problem(s) found - fix the [FAIL] lines above and run this again."))
