"""
Mini Project 7 - Chat with Your Data (text-to-SQL) (advanced)

Ask a business question in plain English; the model writes SQL, the app runs it SAFELY, then shows the table,
a chart and a plain-English answer.
What it shows:
  * give the model the SCHEMA (not the data) - it writes the query, your database does the counting  - Session 9
  * STRUCTURED OUTPUT: {sql, explanation, chart} as a Pydantic object                               - Session 10
  * SAFETY: read-only connection, SELECT-only check, one statement, row limit                       - Session 28
  * SELF-CORRECTION: if the SQL fails, the error goes back to the model for one more try            - Sessions 17-18
  * the model never sees all your data - only the schema and, for the final answer, the result rows

Run (from this folder):   python make_sample_db.py   (once)   then   streamlit run app.py
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))   # find llm.py
import re
import sqlite3
from typing import Literal
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from llm import PROVIDERS, ask, ask_json, friendly_error, model_name

DB = pathlib.Path(__file__).with_name("sales.db")
MAX_ROWS = 200


class SQLAnswer(BaseModel):
    sql: str = Field(description="ONE SQLite SELECT query that answers the question")
    explanation: str = Field(description="One sentence: what the query does, for a non-technical user")
    chart: Literal["bar", "line", "none"] = Field(description="bar for comparisons, line for trends over time")


def schema_text():
    """The CREATE TABLE statements plus 2 example rows per table: enough for the model to write good SQL."""
    con = sqlite3.connect(DB)
    parts = []
    for (name, sql) in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'"):
        rows = con.execute(f"SELECT * FROM {name} LIMIT 2").fetchall()
        parts.append(f"{sql};\n-- example rows: {rows}")
    con.close()
    return "\n\n".join(parts)


def run_safely(sql):
    """Guardrails in CODE, not just in the prompt: only one SELECT, read-only, limited rows."""
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        raise ValueError("Only one statement is allowed.")
    if not re.match(r"(?is)^\s*(select|with)\b", sql):
        raise ValueError("Only SELECT queries are allowed.")
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)            # read-only: even a sneaky DELETE would fail
    try:
        return pd.read_sql_query(f"SELECT * FROM ({sql}) LIMIT {MAX_ROWS}", con)
    finally:
        con.close()


st.set_page_config(page_title="Chat with your data", page_icon="🗄️", layout="wide")
st.title("🗄️ Chat with Your Data")
if not DB.exists():
    st.warning("No database yet: run `python make_sample_db.py` in this folder, then refresh.")
    st.stop()

with st.sidebar:
    provider = st.radio("AI provider", PROVIDERS)
    st.caption(f"Model: `{model_name(provider)}`")
    with st.expander("The schema the model sees"):
        st.code(schema_text(), language="sql")

examples = ["Which 5 products made the most revenue?", "Monthly revenue in 2026 as a trend",
            "Which city has the most customers?", "Who are our top 3 customers by total spend?",
            "Average order value per product category"]
question = st.selectbox("Try an example, or type your own below", examples)
question = st.text_input("Your question", value=question)

if st.button("▶️ Ask", type="primary"):
    try:
        prompt = (f"<schema>\n{schema_text()}\n</schema>\nRevenue = products.price * orders.quantity. "
                  f"Dates are TEXT in YYYY-MM-DD format (use strftime). Question: {question}")
        # STEP 1: the model writes SQL (structured output)
        with st.spinner("Writing SQL..."):
            plan = ask_json(provider, prompt, SQLAnswer)
        # STEP 2: run it safely; if it fails, show the model its error once (self-correction)
        try:
            df = run_safely(plan.sql)
        except Exception as error:
            st.caption(f"First attempt failed ({error}); asking the model to fix its SQL...")
            plan = ask_json(provider, prompt + f"\n\nYour previous SQL failed.\n<sql>{plan.sql}</sql>\n"
                                               f"<error>{error}</error>\nWrite a corrected query.", SQLAnswer)
            df = run_safely(plan.sql)
        st.markdown(f"**How:** {plan.explanation}")
        st.code(plan.sql, language="sql")
        # STEP 3: show the data, and a chart when it makes sense
        st.dataframe(df, hide_index=True)
        if plan.chart != "none" and len(df.columns) >= 2 and len(df) > 1:
            data = df.set_index(df.columns[0])[df.columns[1]]
            if plan.chart == "bar":
                st.bar_chart(data)
            else:
                st.line_chart(data)
        # STEP 4: a plain-English answer from the RESULT rows only (not the whole database)
        with st.spinner("Explaining the result..."):
            st.success(ask(provider, f"Question: {question}\n<result>\n{df.head(50).to_csv(index=False)}\n</result>\n"
                                     "Answer the question in 1-3 sentences using only this result. Use rupees (Rs)."))
    except (Exception, SystemExit) as e:
        st.error(friendly_error(e))
