"""
Mini Project 5 - Travel Planner Agent (tools + the agent loop) (advanced)

Describe a trip; the agent decides which tools it needs (weather, distance, budget, attractions), calls them,
and writes a day-by-day plan. The app shows every tool call, so you can watch the agent think.
What it shows:
  * TOOL USE: tools = name + description + JSON schema; the model asks, YOUR code runs them     - Session 17
  * THE AGENT LOOP: ask -> run tools -> send results -> repeat until it answers                 - Session 18
  * GUARDRAILS: a step limit, "use tools for facts, never invent prices", errors returned to the model
  * the same loop for Gemini and OpenAI: see run_agent() in ../llm.py

Run (from this folder):   streamlit run app.py      (weather and distances need internet access to open-meteo.com)
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import streamlit as st
from llm import PROVIDERS, friendly_error, model_name, run_agent
from tools import CITY_COSTS, IMPL, SCHEMAS

SYSTEM = """You are a friendly Indian travel planner.
- Use the tools for every fact: weather, distances, costs and attractions. Never invent prices or temperatures.
- If a tool returns an error, adapt (for example, say there's no cost data for that city) - don't retry forever.
- Finish with: a short summary, a day-by-day plan, the budget (from estimate_budget), weather tips, and how to get there."""

st.set_page_config(page_title="Travel Planner Agent", page_icon="🧳")
st.title("🧳 Travel Planner Agent")

with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    max_steps = st.slider("Guardrail: max agent steps", 2, 12, 8)
    st.caption(f"Model: `{model_name(provider)}`")
    st.caption("Cities with cost data: " + ", ".join(c.title() for c in CITY_COSTS))

examples = ["Plan a 3-day budget trip to Goa from Hyderabad for 2 friends.",
            "Is it a good week to visit Manali? 4 days, comfort style, from Delhi.",
            "Weekend in Jaipur for a family of 4 from Mumbai: plan and cost."]
choice = st.selectbox("Pick an example or write your own below", examples)
request = st.text_area("Your trip", value=choice, height=80)

if st.button("🗺️ Plan my trip", type="primary"):
    try:
        with st.spinner("The agent is working..."):
            answer, steps = run_agent(provider, SYSTEM, request, SCHEMAS, IMPL, max_steps=max_steps)
        # Show the agent's work: every tool call with its arguments and result
        with st.expander(f"🛠️ The agent made {len(steps)} tool calls - see them", expanded=False):
            for i, (name, args, result) in enumerate(steps, 1):
                icon = "❌" if isinstance(result, dict) and "error" in result else "✅"
                st.markdown(f"**{i}. {icon} `{name}`** `{args}`")
                st.json(result, expanded=False)
        st.markdown(answer)
    except (Exception, SystemExit) as e:
        st.error(friendly_error(e))
