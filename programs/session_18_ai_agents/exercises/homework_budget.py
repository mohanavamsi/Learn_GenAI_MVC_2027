"""
Session 18 homework: add guardrails to the research agent.
TODO:
  1. Add a TOKEN BUDGET: sum usage tokens every step and stop when over 50,000.
  2. Detect repeated identical tool calls (same name + args twice) and stop.
  3. Add a `todo` tool the agent uses to keep a checklist of sub-questions.
"""
