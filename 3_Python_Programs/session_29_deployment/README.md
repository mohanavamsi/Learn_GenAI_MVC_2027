# Session 29 – Deploying GenAI Apps (Programs)

> **Level:** 🔴 Advanced · **API key:** Gemini or OpenAI · **GPU:** no · **Gemini free-tier requests:** 1 per message

| # | Program | What you'll learn |
|---|---|---|
| 1 | `app_streamlit.py` | `streamlit run app_streamlit.py`: a streaming chat UI with a provider switch |
| 2 | `api_fastapi.py` | `uvicorn api_fastapi:app`: validation, rate limit, SSE streaming, JSON logs, friendly errors. Set `PROVIDER=openai` or `gemini`. |
| 3 | `Dockerfile` | Build from the `3_Python_Programs/` folder; secrets come from `-e` variables, never the image |
| 4 | `github_evals_workflow.yml` | Run the evals in CI on every pull request; `--min-judge` makes the build fail when quality drops |
| 5 | `03_tracing_otel.py` | 🆕 Tracing with OpenTelemetry: every step of one request as timed spans with model and token counts |

Rule #1: API keys live only on the backend.
