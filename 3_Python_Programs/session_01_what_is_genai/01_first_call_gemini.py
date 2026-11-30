"""
Session 1 - Part 5 (35:00-50:00) - Your first LLM call with Google Gemini.

Same program as 01_first_call_openai.py, written with the google-genai SDK,
so you can compare the two APIs line by line.

Run:      python 01_first_call_gemini.py
Expected: a 3-sentence kid-friendly explanation + token counts.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from common.config import gemini_client, gemini_config, GEMINI_MODEL

# STEP 1: create the client. It reads GEMINI_API_KEY from 3_Python_Programs/.env
client = gemini_client()

# STEP 2: send a request. Settings go in a config object.
# gemini_config() = types.GenerateContentConfig with Gemini 'thinking' switched off (see common/config.py).
response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents="Explain Generative AI to a 10-year-old in 3 sentences.",
    config=gemini_config(max_output_tokens=300),
)

# STEP 3: print the generated text.
print(response.text)

# STEP 4: token usage lives in usage_metadata.
u = response.usage_metadata
print("\nTokens used:", u.prompt_token_count, "in /", u.candidates_token_count, "out")
