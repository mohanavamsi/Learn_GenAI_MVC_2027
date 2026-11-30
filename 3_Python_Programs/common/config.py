"""
Shared configuration for every program in the course.

Why this file exists:
  * API keys and model names are read from the .env file, never written in code.
  * If a key is missing, you get a friendly message instead of a confusing error.
  * Common API problems (daily limit reached, wrong key, retired model, no internet)
    are explained in plain English with the fix, instead of a long traceback.

Every program finds this folder with the "setup line" at its top:
    import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
It walks up from the program's folder until it finds the folder that contains common/,
so `from common.config import ...` works from any session folder.
"""
import builtins
import functools
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

# 3_Python_Programs/ folder = parent of common/
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")          # load keys from 3_Python_Programs/.env

# Print Unicode (Telugu, Hindi, emoji) correctly on the Windows console.
sys.stdout.reconfigure(encoding="utf-8")

# Hide an informational log line the Gemini SDK prints on every call (keeps demo output clean).
import logging
logging.getLogger("google_genai.models").setLevel(logging.ERROR)

# ---- model names (change them in .env, not here) ----
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_SMART_MODEL = os.getenv("OPENAI_SMART_MODEL", "gpt-4.1")
OPENAI_REASONING_MODEL = os.getenv("OPENAI_REASONING_MODEL", "o4-mini")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_SMART_MODEL = os.getenv("GEMINI_SMART_MODEL", "gemini-pro-latest")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


def _require(name: str, url: str) -> str:
    """Return an environment variable or stop with a helpful message."""
    value = os.getenv(name, "").strip()
    if not value:
        sys.exit(
            f"\n[setup needed] {name} is not set.\n"
            f"  1. Get a key here: {url}\n"
            f"  2. Paste it into {ROOT / '.env'}  as  {name}=your-key\n"
        )
    return value


def _openai_timeout():
    """Give up connecting after 15 s (e.g. a blocked network) and on a reply after 120 s.
    The SDK default is 10 minutes, which looks like a frozen program to a learner."""
    import httpx
    return httpx.Timeout(120.0, connect=15.0)


@functools.cache        # reuse ONE client per program (creating many wastes connections)
def openai_client():
    """Create an OpenAI client using OPENAI_API_KEY from .env.
    The OpenAI SDK already retries rate-limit and server errors (2 times by default)."""
    from openai import OpenAI
    return OpenAI(api_key=_require("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
                  timeout=_openai_timeout())


@functools.cache
def async_openai_client():
    """The async version of openai_client(), for asyncio programs (Sessions 11, 19)."""
    from openai import AsyncOpenAI
    return AsyncOpenAI(api_key=_require("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
                       timeout=_openai_timeout())


@functools.cache        # one shared client; it also stays open while requests run
def gemini_client(retries: bool = True):
    """Create a Google Gemini client using GEMINI_API_KEY from .env.

    retries=True : rate-limit (429) and server (5xx) errors are retried automatically with
                   exponential backoff, so short demos don't crash on a busy minute.
    retries=False: no automatic retries (Session 11 writes the retry loop by hand).
    Every request gives up after 90 seconds, so an overloaded model can't freeze a program forever.
    """
    from google import genai
    from google.genai import types
    key = _require("GEMINI_API_KEY", "https://aistudio.google.com/apikey")
    timeout_ms = 90_000                                          # the SDK measures timeouts in milliseconds
    if not retries:
        return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))
    retry = types.HttpRetryOptions(attempts=3, initial_delay=5, max_delay=60,
                                   http_status_codes=[429, 500, 502, 503, 504])
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms, retry_options=retry))


def gemini_config(**settings):
    """Build a Gemini GenerateContentConfig.

    Gemini 2.5+ models "think" before answering, and those hidden thinking tokens count
    against max_output_tokens. For simple demos we switch thinking (almost) OFF so short
    answers aren't cut off. Pass thinking_config yourself to turn it on (Session 10).
    """
    from google.genai import types
    model = settings.pop("_model", GEMINI_MODEL)       # which model the config is for
    # Only "flash" models can turn thinking down; "pro" models always think.
    if "thinking_config" not in settings and "flash" in model:
        version = re.search(r"gemini-(\d+)", model)
        if version and int(version.group(1)) < 3:
            # Gemini 2.x Flash: a thinking budget of 0 switches thinking off
            settings["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif "thinking_level" in types.ThinkingConfig.model_fields:
            # Gemini 3+ rejects budget 0; "minimal" is the lowest level. A few models don't allow
            # "minimal" either: set GEMINI_THINKING_LEVEL=low in .env for those.
            level = os.getenv("GEMINI_THINKING_LEVEL", "").strip().lower() or "minimal"
            settings["thinking_config"] = types.ThinkingConfig(thinking_level=level)
            if level != "minimal" and settings.get("max_output_tokens"):
                settings["max_output_tokens"] += 512        # room for the thinking, so the answer isn't empty
    return types.GenerateContentConfig(**settings)


def data_path(file: str, *parts: str) -> Path:
    """Path to a file inside the calling session's data/ folder.
    Usage: data_path(__file__, "faq.txt")"""
    here = Path(file).resolve().parent
    while not here.name.startswith("session_"):
        here = here.parent
    return here.joinpath("data", *parts)


# =============================================================================================
# Friendly error messages
# ---------------------------------------------------------------------------------------------
# When a program stops because of a COMMON API/SETUP problem, print what it means and how to
# fix it. Programming errors (typos, wrong variable names...) still show the normal traceback,
# because that is what you need to debug your own code.
# Set SHOW_TRACEBACK=1 in .env to always see the full technical details as well.
# =============================================================================================
_NETWORK_ERRORS = {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ReadTimeout",
                   "SSLError", "SSLCertVerificationError", "ConnectionError", "RemoteProtocolError"}


def _explain(exc):
    """Return (title, what_it_means, how_to_fix) for a known problem, or None."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    text = str(exc)
    status = getattr(exc, "status_code", None)              # OpenAI errors
    if status is None and isinstance(getattr(exc, "code", None), int):
        status = exc.code                                    # Gemini errors
    is_api = bool(names & {"OpenAIError", "APIError", "ClientError", "ServerError"}) or status is not None

    if names & _NETWORK_ERRORS or "CERTIFICATE_VERIFY_FAILED" in text:
        return ("Could not reach the AI service (network problem)",
                "Your computer couldn't connect: no internet, a timeout, or a company/college network "
                "that blocks or inspects the connection (that causes 'CERTIFICATE_VERIFY_FAILED').",
                "Check your internet, then try a home network or phone hotspot. On an office network, ask IT.")
    if not is_api:
        return None
    if status == 429 and "insufficient_quota" in text:
        return ("Your OpenAI account has no credit left (429 insufficient_quota)",
                "OpenAI is pay-as-you-go: requests stop when the balance reaches zero.",
                "Add a few dollars at https://platform.openai.com/settings/organization/billing, "
                "or run the *_gemini.py version of this program instead.")
    if status == 429 and ("PerDay" in text or "per day" in text.lower()):
        return ("Gemini free-tier DAILY limit reached (429)",
                "The free tier allows only about 20 requests per day for EACH model, and you've used them up.",
                "Option 1: wait until tomorrow (the limit resets daily).\n"
                "  Option 2: every model has its OWN daily limit. Switch to another model in 3_Python_Programs/.env,\n"
                "            e.g. GEMINI_MODEL=gemini-3.1-flash-lite  (run  python check_setup.py --models  to list them).\n"
                "  Option 3: enable billing in Google AI Studio for much higher limits.")
    if status == 429:
        return ("Too many requests too quickly (429 rate limit)",
                "The provider limits requests per minute. The program already retried a few times.",
                "Wait a minute and run it again. Free tiers have low per-minute limits.")
    if status == 400 and "thinking level" in text.lower():
        return ("This model doesn't accept the course's 'thinking' setting (400)",
                "To keep demos short, the course turns the model's hidden thinking down to 'minimal'. "
                "A few models don't allow that level.",
                "Add  GEMINI_THINKING_LEVEL=low  to 3_Python_Programs/.env, or switch to a model that works with the\n"
                "  defaults, e.g. the course default  GEMINI_MODEL=gemini-3.5-flash-lite")
    if status in (401, 403) or "API key not valid" in text or "API_KEY_INVALID" in text:
        return (f"The API key was rejected ({status or 'invalid key'})",
                "The key in 3_Python_Programs/.env is wrong, incomplete, deleted, or not allowed to use this model.",
                "Copy the key again from the provider's website and paste it right after the = sign in "
                "3_Python_Programs/.env (no quotes, no spaces). Then run:  python check_setup.py --online")
    if status == 404:
        suggestion = re.search(r"use (?:models/)?([\w.\-]+) for", text)
        fix = ("Update the model name in 3_Python_Programs/.env (GEMINI_MODEL=... or OPENAI_MODEL=...).\n"
               "  See which models your key can use:  python check_setup.py --models")
        if suggestion:
            fix = (f"The provider suggests a replacement: {suggestion.group(1)}\n"
                   f"  Put it in 3_Python_Programs/.env, for example  GEMINI_MODEL={suggestion.group(1)}\n"
                   "  See all models your key can use:  python check_setup.py --models")
        return ("Model not found or retired (404)",
                "Providers rename and retire models over time, and some old models are closed to new accounts.",
                fix)
    if status in (500, 502, 503, 504):
        return (f"The AI service is busy or having problems ({status})",
                "This is on the provider's side, not your code. The program already retried a few times.",
                "Wait a few minutes and try again, or switch to another model in 3_Python_Programs/.env.")
    return None


_EXCEPTION_GROUP = getattr(builtins, "BaseExceptionGroup", ())     # exists from Python 3.11


def _first_leaf(exc):
    """Async libraries wrap errors in ExceptionGroups; find the real error inside."""
    while isinstance(exc, _EXCEPTION_GROUP) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def _friendly_excepthook(exc_type, exc, tb):
    if issubclass(exc_type, KeyboardInterrupt):            # Ctrl+C: stop quietly
        print("\nStopped.", file=sys.stderr)
        return
    if issubclass(exc_type, EOFError):                     # Ctrl+Z / Ctrl+D while waiting for input
        print("\nInput closed - stopped.", file=sys.stderr)
        return
    real = _first_leaf(exc)
    explained = _explain(real)
    if explained is None or os.getenv("SHOW_TRACEBACK", "").strip() in ("1", "true", "yes"):
        sys.__excepthook__(exc_type, exc, tb)
    if explained:
        title, meaning, fix = explained
        fix = fix.replace("\n  ", "\n" + " " * 17)          # line up continuation lines under "How to fix:"
        detail = " ".join(str(real).split())[:220]
        print("\n" + "-" * 70 +
              f"\n[problem] {title}\n  What it means: {meaning}\n  How to fix:    {fix}"
              f"\n  Details: {type(real).__name__}: {detail}"
              "\n  (Set SHOW_TRACEBACK=1 in 3_Python_Programs/.env to see the full technical error.)\n" + "-" * 70,
              file=sys.stderr)


sys.excepthook = _friendly_excepthook
