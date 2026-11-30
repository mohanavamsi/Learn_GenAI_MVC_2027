# 🧳 Mini Project 5: Travel Planner Agent

> **Level:** 🔴 Advanced · **Builds on:** Sessions 17, 18 · **API key:** Gemini or OpenAI · **About 3-8 requests per plan** (one per agent step)

Describe a trip. The agent decides which tools it needs (weather, distance, budget, attractions), calls them, and
writes a day-by-day plan. The app shows every tool call, so you can watch the agent work.

## Run it
```bash
cd 3_Python_Programs/mini_projects/05_travel_planner_agent
streamlit run app.py
```
Weather and distances use the free Open-Meteo API (no key, but it needs internet access). Costs and attractions
come from small tables in `tools.py`.

## How it works
```
trip request -> LLM (with 4 tool definitions) --asks for tools--> app runs them --> results back to the LLM
                     ^                                                                   |
                     +------------------- repeat until it answers (max N steps) --------+
```
| Piece | Where | Session |
|---|---|---|
| Tools = functions + JSON schemas | `tools.py` (`IMPL`, `SCHEMAS`) | 17 |
| The agent loop, for both providers | `run_agent()` in `../llm.py` | 17, 18 |
| Guardrails: step limit, "never invent prices" | the sidebar slider, `SYSTEM` | 18 |
| Errors go back to the model | `call_tool()` in `run_agent()` | 17 |
| Showing the agent's work | the 🛠️ expander | 18, 29 |

## Try this
- Ask for a city with no cost data (for example "Paris"). Does the agent admit it, or make something up?
- Set the step limit to 2 and see what happens to a complex request.
- Ask "Which is warmer this week, Goa or Manali?" and count the tool calls.

## Make it yours
- Add a tool such as `train_options(from_city, to_city)` or `hotel_search(city, budget)`.
- Trace it: add spans like Session 29's `04_trace_agent_gemini.py` to see cost per step.
- Rebuild it with LangGraph (Session 16, `03_agent_langgraph_*.py`) and add a human-approval step before "booking".
